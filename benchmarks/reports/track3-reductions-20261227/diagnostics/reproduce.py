"""Relocate the frozen exploratory scripts without changing solver code."""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("structure", "local", "bounds", "optional-da"))
    parser.add_argument("--baseline", type=pathlib.Path, required=True)
    parser.add_argument("--candidate", type=pathlib.Path, required=True)
    parser.add_argument("--inputs", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    provenance = json.loads((HERE / "provenance.json").read_text())
    for label in ("baseline", "candidate"):
        checkout = getattr(args, label).resolve()
        source = provenance["sources"][label]
        commit = subprocess.check_output(
            ["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True
        ).strip()
        if commit != source["commit"]:
            raise ValueError(f"{label}: checkout commit differs")
        for name, digest in source["retrospective_files_sha256"].items():
            if sha(checkout / name) != digest:
                raise ValueError(f"{label}: source differs: {name}")
    inputs = args.inputs.resolve()
    for name in provenance["stage_inputs"][args.stage]:
        if sha(inputs / name) != provenance["inputs_sha256"][name]:
            raise ValueError(f"Input checksum differs: {name}")
    output = args.output.resolve()
    if output == HERE or HERE in output.parents:
        raise ValueError("Write reproductions outside the published artifact")
    output.mkdir(parents=True, exist_ok=True)
    script_name = {"structure": "structure.py", "local": "candidates.py",
                   "bounds": "candidates.py", "optional-da": "optional_da.py"}[args.stage]
    original = HERE / "frozen" / script_name
    if sha(original) != provenance["artifact_sha256"]["frozen/" + script_name]:
        raise ValueError("Frozen script checksum differs")
    text = original.read_text()
    replacements = {
        "'/private/tmp/steinerpy-postmerge-baseline'": repr(str(args.baseline.resolve())),
        "'/private/tmp/steinerpy-local-bottleneck'": repr(str(args.candidate.resolve())),
        "'/private/tmp/steinerpy-pace-inputs/Track3'": repr(str(inputs)),
        "'/private/tmp/steinerpy-dp-inputs/Track3'": repr(str(inputs)),
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    if args.stage == "structure":
        # Preserve its original observation order; a flat input directory must
        # not be globbed twice after replacing the two historical directories.
        lines = text.splitlines()
        names = provenance["stage_inputs"]["structure"]
        lines = [f"FILES=[pathlib.Path({str(inputs)!r})/n for n in {names!r}]"
                 if line.startswith("FILES=") else line for line in lines]
        text = "\n".join(lines) + "\n"
    target = output / script_name
    target.write_text(text)
    command = [sys.executable, str(target)]
    if args.stage in ("local", "bounds"):
        command.append(args.stage)
    (output / "relocation.json").write_text(json.dumps({
        "stage": args.stage, "frozen_script_sha256": sha(original),
        "relocated_script_sha256": sha(target), "replacements": replacements,
        "command": command, "prepare_only": args.prepare_only,
        "note": "Only source/input paths and the explicit structure input list are relocated."
    }, indent=2) + "\n")
    if not args.prepare_only:
        subprocess.run(command, cwd=output, check=True)


if __name__ == "__main__":
    main()
