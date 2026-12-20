"""Execute a selected notebook range in fresh project kernels."""
import os, sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parent
os.environ["PATH"]=str(Path(sys.executable).parent)+os.pathsep+os.environ["PATH"]
os.environ["JUPYTER_PATH"]=str(Path(sys.prefix)/"share/jupyter")
start=int(sys.argv[1]) if len(sys.argv)>1 else 3
end=int(sys.argv[2]) if len(sys.argv)>2 else 13
for i in range(start,end+1):
    path,=list((root/"notebooks").glob(f"{i:02d}_*.ipynb"))
    print(path.name,flush=True)
    nb=nbformat.read(path,4)
    nbformat.validate(nb)
    NotebookClient(nb,timeout=600,record_timing=False).execute(cwd=str(path.parent))
    nbformat.write(nb,path)
