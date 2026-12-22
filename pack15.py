"""Build and verify a shareable archive. Excludes models and user sessions."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FILES = """
README.md README_ZH.md README_EN.md CONTRIBUTING.md LICENSE INSTALL_PROMPT.md .gitignore
setup14.py requirements.txt run.sh Launch.cmd Demo.cmd chat14.py probes15.py tap15.py references15.json
chat.css chat.js verify15.py test_local15.py test_tap15.py test_probes15.py test_references15.py test_setup14.py test_chat14.py
webtest15.cjs Monitor-ZH.cmd Monitor-EN.cmd HF-Local.cmd
dashboard.html monitor.js monitor.css symbol.svg
monitor13.py torchprobe13.py patterns13.py encoding13.py resources12.py
demos13.py hf13.py example13.py verify13.py pack15.py webtest13.cjs
test_demos13.py test_dimensions13.py test_monitor13.py test_patterns13.py
test_resources12.py test_torchprobe13.py
example-checks.json monitor-zh.png monitor-en.png monitor-ffn.png
""".split()


def main():
    archive = ROOT.parent / 'LLM-Safety-Monitor.zip'
    with ZipFile(archive, 'w', compression=ZIP_DEFLATED, compresslevel=7) as z:
        for name in FILES:
            path = ROOT / name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(name)
            z.write(path, 'LLM-Safety-Monitor/' + name)
    with TemporaryDirectory() as where, ZipFile(archive) as z:
        if z.testzip() is not None or len(z.namelist()) != len(FILES):
            raise RuntimeError('Bad zip')
        z.extractall(where)
        work = Path(where) / 'LLM-Safety-Monitor'
        for name in FILES:
            if (work/name).read_bytes() != (ROOT/name).read_bytes():
                raise RuntimeError(name)
        # Check the actual launch module from an unpacked source-only archive.
        subprocess.run([sys.executable,'-B','chat14.py','--help'],cwd=work,check=True,stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable,'-B','-X','utf8','-m','unittest','discover'],cwd=work,check=True)
    print('Verified',len(FILES),'files',archive.stat().st_size,'bytes')
    print('SHA256',sha256(archive.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
