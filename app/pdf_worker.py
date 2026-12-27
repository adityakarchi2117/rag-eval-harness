"""One PDF per process. The parent enforces the wall-clock deadline."""

import sys
from io import BytesIO


def main() -> None:
    if sys.platform.startswith("linux"):
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (5, 5))

    from pypdf import PdfReader

    reader = PdfReader(BytesIO(sys.stdin.buffer.read(2_000_001)))
    if reader.is_encrypted or len(reader.pages) > 40:
        raise ValueError("Unsupported PDF")
    text = ""
    for page in reader.pages:
        text += ("\n\n" if text else "") + page.extract_text()
        if len(text) > 32768:
            raise ValueError("PDF text exceeds limit")
    sys.stdout.buffer.write(text.encode("utf8"))


if __name__ == "__main__":
    main()
