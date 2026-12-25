#!/usr/bin/env python3
"""Pre-flight check before deploying this app on Streamlit Community Cloud.

Run it inside your repository folder (the one you push to GitHub):

    python deploy/check_deploy.py
    python check_deploy.py --root path/to/your/repo      # if you copied this file elsewhere

It never changes anything. It checks:
  1. the files the app needs are present
  2. requirements.txt provides every library the app imports (and is not bloated)
  3. a trained model and a matching class_names.json exist, and the model loads
  4. git will actually push those files (not .gitignored, not forgotten) and none exceed GitHub's limit
  5. the app starts headlessly, the way Streamlit Cloud will start it

Options: --no-load (skip loading the model), --skip-app (skip the headless run).
"""
import argparse
import ast
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

REQUIRED = [
    "app/app.py",
    "app/recommendations.json",
    "src/preprocess.py",
    "src/gradcam.py",
    "src/recommend.py",
    "requirements.txt",
]
# import name -> pip package names that provide it
PIP_FOR = {
    "PIL": {"pillow"},
    "sklearn": {"scikit-learn"},
    "tensorflow": {"tensorflow", "tensorflow-cpu"},
    "keras": {"keras", "tensorflow", "tensorflow-cpu"},
    "numpy": {"numpy", "tensorflow", "tensorflow-cpu"},   # TensorFlow depends on numpy
    "cv2": {"opencv-python", "opencv-python-headless"},
    "yaml": {"pyyaml"},
}
TRAINING_ONLY = {"scikit-learn", "seaborn", "pandas", "kaggle", "jupyter", "notebook"}
GITHUB_LIMIT_MB, GITHUB_WEB_MB = 100, 25     # git push limit; website upload limit

problems, warnings = [], []


def ok(msg):
    print(f"  [ OK ] {msg}")


def warn(msg):
    warnings.append(msg)
    print(f"  [WARN] {msg}")


def fail(msg):
    problems.append(msg)
    print(f"  [FAIL] {msg}")


def section(title):
    print(f"\n{title}")


def parse_requirements(path):
    names = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.split("#")[0].strip()
        if not line or line.startswith("-"):
            continue
        m = re.match(r"[A-Za-z0-9_.\-]+", line)
        if m:
            names.add(m.group(0).lower().replace("_", "-"))
    return names


def module_level_imports(path):
    """Top-level third-party imports that run when the file is imported (function bodies excluded)."""
    found = set()

    def visit(node):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                continue
            if isinstance(child, ast.Import):
                found.update(a.name.split(".")[0] for a in child.names)
            elif isinstance(child, ast.ImportFrom) and child.level == 0 and child.module:
                found.add(child.module.split(".")[0])
            visit(child)

    visit(ast.parse(path.read_text(encoding="utf-8")))
    return found


def find_model(root):
    """Same lookup order as the app."""
    env = os.environ.get("MODEL_PATH")
    if env:
        return Path(env)
    mdir = root / "models"
    for name in ("best.keras", "efficientnetb0.keras"):
        if (mdir / name).exists():
            return mdir / name
    found = sorted(mdir.glob("*.keras")) if mdir.is_dir() else []
    return found[0] if found else None


def git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)


def check_files(root):
    section("1. Required files")
    for rel in REQUIRED:
        if (root / rel).exists():
            ok(rel)
        else:
            fail(f"{rel} is missing. Upload it to your repo.")
            if rel == "app/app.py":
                sub = sorted(p.parent.parent for p in root.glob("*/app/app.py"))
                if sub:
                    print(f"         Your project seems to be inside the sub-folder '{sub[0].name}/'. "
                          f"Run this check with --root {sub[0].name}, and on Streamlit use the main "
                          f"file path '{sub[0].name}/app.py'.")
    if (root / "app.py").exists():
        ok("app.py (root entry point), so the default main file path 'app.py' works")
    else:
        warn("No app.py at the repo root. In Streamlit's settings set the main file path to 'app/app.py'.")


def check_requirements(root):
    section("2. requirements.txt and imports")
    req_file = root / "requirements.txt"
    if not req_file.exists():
        return
    reqs = parse_requirements(req_file)
    if not reqs & {"tensorflow", "tensorflow-cpu"}:
        fail("requirements.txt has no tensorflow-cpu (or tensorflow).")
    if "streamlit" not in reqs:
        warn("requirements.txt does not list streamlit (Streamlit Cloud usually adds it, but list it).")
    if "tensorflow" in reqs and "tensorflow-cpu" not in reqs:
        warn("Use 'tensorflow-cpu' instead of 'tensorflow': smaller install on the free tier.")
    heavy = sorted(reqs & TRAINING_ONLY)
    if heavy:
        warn(f"requirements.txt includes training-only libraries ({', '.join(heavy)}). The app does not need "
             "them; they slow the install and use memory. Put them in requirements-train.txt.")

    local = {p.stem for d in ("src", "app") for p in (root / d).glob("*.py")}
    local |= {Path(r).stem for r in REQUIRED if r.endswith(".py")}      # reported as missing in step 1
    stdlib = set(sys.stdlib_module_names) if hasattr(sys, "stdlib_module_names") else set()
    files = [p for p in (root / "app.py", root / "app/app.py", root / "src/preprocess.py",
                         root / "src/gradcam.py", root / "src/recommend.py") if p.exists()]
    clean = True
    for f in files:
        try:
            mods = module_level_imports(f)
        except SyntaxError as e:
            fail(f"{f.relative_to(root)} has a syntax error: {e}")
            clean = False
            continue
        for mod in sorted(mods - stdlib - local - {"streamlit"}):
            if not (PIP_FOR.get(mod, {mod.lower()}) & reqs):
                clean = False
                hint = ""
                if mod == "sklearn":
                    hint = (" Your src/preprocess.py is an old version; replace it with the latest one "
                            "(it imports scikit-learn only inside a function).")
                fail(f"{f.relative_to(root)} imports '{mod}', but requirements.txt does not provide it.{hint}")
    if clean:
        ok("every library imported at start-up is listed in requirements.txt")


def check_model(root, load):
    section("3. Trained model and class list")
    model = find_model(root)
    if model is None:
        h5 = list((root / "models").glob("*.h5")) if (root / "models").is_dir() else []
        if h5:
            fail("Only .h5 files found in models/. The app loads .keras files; train.py writes one "
                 "(models/<name>.keras).")
        else:
            fail("No trained model found. Put models/<name>.keras and models/class_names.json in the repo "
                 "(train with notebooks/train_on_colab.ipynb). Without them the app deploys but shows "
                 "'Model files not found'.")
        return None
    mb = model.stat().st_size / 1e6
    ok(f"model: {model.relative_to(root) if root in model.parents else model} ({mb:.0f} MB)")
    names_file = model.parent / "class_names.json"
    names = None
    if not names_file.exists():
        fail(f"{names_file.name} is missing next to the model. Use the one written by the same training run.")
    else:
        try:
            names = json.loads(names_file.read_text(encoding="utf-8"))
            if isinstance(names, list) and names:
                ok(f"{names_file.name}: {len(names)} classes")
            else:
                fail(f"{names_file.name} must be a non-empty JSON list.")
                names = None
        except json.JSONDecodeError as e:
            fail(f"{names_file.name} is not valid JSON: {e}")
    if not load:
        return model
    try:
        import tensorflow as tf  # noqa: F401
    except ImportError:
        warn("TensorFlow is not installed here, so the model was not test-loaded.")
        return model
    try:
        sys.path.insert(0, str(root / "src"))
        import preprocess  # noqa: F401  (registers the custom preprocessing layer)
    except Exception as e:  # noqa: BLE001
        fail(f"Could not import src/preprocess.py: {type(e).__name__}: {str(e)[:200]}")
        return model
    try:
        m = tf.keras.models.load_model(model)
    except Exception as e:  # noqa: BLE001
        fail(f"The model does not load with TensorFlow {tf.__version__}: {type(e).__name__}: {str(e)[:250]}. "
             "Deploy with the same TensorFlow version you trained with (pin it in requirements.txt).")
        return model
    ok(f"model loads with TensorFlow {tf.__version__}")
    if names is not None:
        n_out = m.output_shape[-1]
        if n_out == len(names):
            ok(f"model outputs ({n_out}) match the class list")
        else:
            fail(f"model has {n_out} outputs but class_names.json lists {len(names)} classes. "
                 "They are from different training runs.")
    return model


def check_git(root, model):
    section("4. What git will push")
    names_file = model.parent / "class_names.json" if model else None
    if shutil.which("git") and (root / ".git").exists():
        for f in (p for p in (model, names_file) if p and p.exists()):
            rel = str(f.relative_to(root)) if root in f.parents else str(f)
            if git(root, "ls-files", "--error-unmatch", rel).returncode == 0:
                ok(f"{rel} is committed")
            elif git(root, "check-ignore", "-q", rel).returncode == 0:
                fail(f"{rel} is ignored by .gitignore, so it will NOT be pushed. Remove the rule or run "
                     f"'git add -f {rel}'.")
            else:
                fail(f"{rel} is not committed, so GitHub (and Streamlit) will not have it. Run: "
                     f"git add {rel} && git commit -m 'Add model' && git push")
        ahead = git(root, "rev-list", "--count", "@{u}..HEAD")
        if ahead.returncode != 0:
            warn("No upstream branch is configured, so I cannot tell whether your commits are on GitHub. "
                 "Run 'git push -u origin main' (or check your repo page on GitHub).")
        elif int(ahead.stdout.strip() or 0) > 0:
            warn(f"{ahead.stdout.strip()} commit(s) have not been pushed to GitHub yet. Run: git push")
        else:
            ok("all commits are pushed to GitHub")
        status = git(root, "status", "--porcelain").stdout.strip()
        if status:
            warn(f"{len(status.splitlines())} uncommitted change(s). Streamlit deploys what is on GitHub, "
                 "so commit and push them.")
        else:
            ok("working tree is clean (everything is committed)")
    else:
        warn("No git repository found here, so I cannot check what will be pushed. Open your repo page on "
             "GitHub and confirm the model and class_names.json are listed there.")
    skip = {".git", "node_modules", "venv", ".venv", "data", "__pycache__"}
    big = []
    for dirpath, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip]
        for fn in files:
            p = Path(dirpath) / fn
            try:
                mb = p.stat().st_size / 1e6
            except OSError:
                continue
            if mb >= GITHUB_WEB_MB:
                big.append((mb, p))
    for mb, p in sorted(big, reverse=True):
        if mb >= GITHUB_LIMIT_MB:
            fail(f"{p.relative_to(root)} is {mb:.0f} MB: GitHub rejects files over {GITHUB_LIMIT_MB} MB. "
                 "Use a smaller model (EfficientNetB0 or MobileNetV2) or Git LFS.")
        else:
            warn(f"{p.relative_to(root)} is {mb:.0f} MB. GitHub's website upload accepts only {GITHUB_WEB_MB} MB per "
                 f"file ('git push' allows {GITHUB_LIMIT_MB} MB), so upload it with git or GitHub Desktop, or "
                 "use a smaller model (EfficientNetB0 or MobileNetV2).")
    if not big:
        ok(f"no file is larger than {GITHUB_WEB_MB} MB (so even the GitHub website can take them)")


def check_app(root):
    section("5. Start the app headlessly")
    main = root / "app.py" if (root / "app.py").exists() else root / "app/app.py"
    try:
        from streamlit.testing.v1 import AppTest
    except ImportError:
        warn("Streamlit is not installed here (pip install streamlit), so the app was not started.")
        return
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    try:
        at = AppTest.from_file(str(main), default_timeout=180).run()
    except Exception as e:  # noqa: BLE001
        fail(f"The app crashed on start-up: {type(e).__name__}: {str(e)[:250]}")
        return
    if at.exception:
        fail("The app raised an error on start-up: " + str(at.exception[0].value)[:250])
    elif at.error:
        fail("The app shows an error: " + str(at.error[0].value)[:250])
    else:
        ok(f"{main.relative_to(root)} starts and shows the upload page")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=".", help="repository folder (default: current folder)")
    ap.add_argument("--no-load", action="store_true", help="do not load the model")
    ap.add_argument("--skip-app", action="store_true", help="do not start the app")
    ap.add_argument("--remote-model", action="store_true",
                    help="the model is downloaded at runtime (MODEL_URL), not stored in the repo")
    args = ap.parse_args()
    root = Path(args.root).resolve()
    print(f"Checking {root}")

    check_files(root)
    check_requirements(root)
    if args.remote_model:
        section("3. Trained model and class list")
        warn("Model checks skipped (--remote-model). In Streamlit Cloud open Manage app > Settings > Secrets "
             "and make sure the model URL your app reads is set, and that it is a direct link to a .keras file.")
        model = None
    else:
        model = check_model(root, load=not args.no_load)
    check_git(root, model)
    if args.skip_app or args.remote_model:
        section("5. Start the app headlessly\n  [SKIP] not run with --skip-app / --remote-model")
    elif problems:
        section("5. Start the app headlessly\n  [SKIP] fix the problems above first")
    else:
        check_app(root)

    print("\n" + "=" * 60)
    if problems:
        print(f"NOT READY: {len(problems)} problem(s) to fix, {len(warnings)} warning(s).")
        for i, p in enumerate(problems, 1):
            print(f" {i}. {p}")
        sys.exit(1)
    print(f"READY to deploy ({len(warnings)} warning(s)).")
    main_file = "app.py" if (root / "app.py").exists() else "app/app.py"
    print("\nOn share.streamlit.io choose 'Create app' and use:")
    print(f"  Main file path : {main_file}")
    print("  Python version : 3.11 (Advanced settings; changing it later means redeploying)")
    print("  Dependencies   : requirements.txt in the repo")


if __name__ == "__main__":
    main()
