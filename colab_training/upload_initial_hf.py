"""Upload initial 22-epoch snapshot and package to a dedicated HF dataset branch."""
import argparse, os
from pathlib import Path
from huggingface_hub import HfApi, CommitOperationAdd
from hf_sync import REPO,BRANCH,PREFIX,digest,commit

EXPECTED={'last_resume.pt':'1bbaa38751c6fb47ac7dd08252a05e611b036c1eed5a9f70440f602eac952bce','best_resume.pt':'07212dd6d3222f4a402ad47c088365b89910fe6277d0ff138160052515649dbf','results.csv':'11efe5cac093fa532d6f0c1ec30d61cb5c5dcb17e8768766babd56deabcb96fc'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--files',type=Path,required=True);a=p.parse_args();token=os.environ.get('HF_TOKEN')
 if not token: raise SystemExit('HF_TOKEN is required; use Colab Secret hf_token, not a token in source code.')
 files={name:a.files/name for name in ['colab_training.zip',*EXPECTED]}
 for name,path in files.items():
  if not path.is_file(): raise FileNotFoundError(path)
  if name in EXPECTED and digest(path)!=EXPECTED[name]:raise ValueError(f'Unexpected checksum: {name}')
 api=HfApi(token=token);info=api.repo_info(REPO,repo_type='dataset',token=token)
 if not info.private:raise SystemExit('Repository is not private; refusing to upload checkpoint')
 refs=api.list_repo_refs(REPO,repo_type='dataset',token=token)
 if BRANCH not in {b.name for b in refs.branches}:api.create_branch(REPO,branch=BRANCH,revision='main',repo_type='dataset',token=token)
 if api.file_exists(REPO,f'{PREFIX}/last_resume.pt',repo_type='dataset',revision=BRANCH,token=token):raise SystemExit('Remote checkpoint exists; refusing to overwrite possible training progress.')
 commit(api,files,22,token)
 print('Initial snapshot uploaded to',REPO,'branch',BRANCH,'prefix',PREFIX)
if __name__=='__main__':main()
