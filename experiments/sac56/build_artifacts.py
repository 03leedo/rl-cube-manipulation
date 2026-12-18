from pathlib import Path
import os,zipfile,shutil,yaml
from robot.adapter import policy_config,read_yaml,load_policy
p=Path("policies/free_sac_56_anchor140")
p.mkdir(exist_ok=True)
s=Path("runs/anchor_ext")
shutil.copyfile(s/"policy_140000.zip",p/"policy_final.zip")
cfg=read_yaml(s/"config_resolved.yaml")
cfg['continuation'].update(checkpoint_steps=140000,steps=20000,run_target_steps=180000)
(p/"config_resolved.yaml").write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
models=[Path('policies/free_sac_56_mix'),p]
f=Path('config.yaml')
for d in models:
 model=d/"policy_final.zip"
 load_policy(model,f,policy_config(read_yaml(f),f,model))
 print('valid',model)
out=Path(os.environ['OUT'])/'sac56-models-evaluation.zip'
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
 for d in models:
  for f in ['config_resolved.yaml','policy_final.zip']:z.write(d/f)
 for f in "sim_mj proxy wrist bench retest validate summary report tables train balanced selection pack_mix continue_sac domain anchor ablate check plot_trace screen".split(): z.write(f+".py")
 for f in ['comparison.csv','ablation.jsonl','search.jsonl','balanced.jsonl','tests_offline.log','onsite_angle.jsonl','selection.jsonl']:z.write(f)
 for f in Path("runs").glob("*.jsonl"):z.write(f)
 for k in ['free_sac_56','free_sac_56_mix']:
  for f in ['arm','mu','repeat']:z.write(k+'_'+f+'.jsonl')
 z.write("SAC56_README.md")
with zipfile.ZipFile(out) as z:print(len(z.namelist()),z.testzip(),out.stat().st_size)
