"""Restore the four original eight-NPU run1 MP4s from this fork snapshot."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryFile
from zipfile import ZipFile

EXPECTED = {
    "base": "bbd03ae0cedca6a05a01bdbe5d97e1790cadea3b0c4ee214db2a5d35f54011f6",
    "dit": "0504b491d7ee07fb0cdb82c4408428ce08229bb0e63ff2e94e5f458bcc03abaf",
    "vae": "35c058f1ccdc221810ba22dc27e786be7dd5fdb57fa192c04db484bf3a509e6a",
    "both": "19374f76338a685cd4db992c56c2dd7efef78a2a46c5b5ba1f74e0c70f4dadb0",
}


def restore(directory, arm, checksum):
    stem = f"h3-8npu-{arm}-run1"
    filename = stem + ".mp4"
    parts = sorted(directory.glob(stem + ".zip.[0-9][0-9][0-9]"))
    if not parts:
        raise FileNotFoundError(f"Missing archive parts for {filename}")
    with TemporaryFile() as archive:
        for index, part in enumerate(parts, start=1):
            if part.suffix != f".{index:03d}":
                raise ValueError(f"Missing part {index} for {filename}")
            archive.write(part.read_bytes())
        archive.seek(0)
        with ZipFile(archive) as zipped:
            data = zipped.read(filename)
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f"Original checksum mismatch for {filename}")
    destination = directory / filename
    if destination.exists():
        if sha256(destination.read_bytes()).hexdigest() != checksum:
            raise FileExistsError(f"A different file exists at {destination}")
    else:
        with destination.open("xb") as output:
            output.write(data)
    print(f"{checksum}  {filename}")


if __name__ == "__main__":
    for arm, checksum in EXPECTED.items():
        restore(Path(__file__).resolve().parent, arm, checksum)
