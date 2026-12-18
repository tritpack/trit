import hashlib
import sys
from pathlib import Path
from string import Template


def render(tag: str, repository: str, assets: Path) -> str:
    values = {
        "repository": repository,
        "version": tag.removeprefix("v"),
        "release_url": f"https://github.com/{repository}/releases/download/{tag}",
    }
    for platform, key in (
        ("macos-arm64", "macos_arm64"),
        ("macos-x86_64", "macos_intel"),
        ("linux-arm64", "linux_arm64"),
        ("linux-x86_64", "linux_intel"),
    ):
        name = f"trit-{tag}-{platform}.tar.gz"
        checksum, filename = (assets / f"{name}.sha256").read_text().split()
        actual = hashlib.sha256((assets / name).read_bytes()).hexdigest()
        if filename != name or checksum != actual:
            raise ValueError(f"checksum mismatch for {name}")
        values[f"{key}_archive"] = name
        values[f"{key}_sha256"] = checksum

    template = Path(__file__).with_name("trit.rb.in").read_text()
    return Template(template).substitute(values)


if __name__ == "__main__":
    tag, repository, directory = sys.argv[1:]
    sys.stdout.write(render(tag, repository, Path(directory)))
