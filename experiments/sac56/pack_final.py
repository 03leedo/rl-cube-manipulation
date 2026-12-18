from pathlib import Path
import shutil, yaml, json
from robot.adapter import policy_config,read_yaml,load_policy
dst=Path('policies/free_sac_56_smooth_sim')
dst.mkdir(exist_ok=True)
shutil.copyfile("runs/best1.zip",dst/'policy_final.zip')
cfg=read_yaml("policies/free_sac_56/config_resolved.yaml")
cfg['control']['full'].update(min_height_m=.0189,action_scale_m=.008*.32,yaw_scale_rad=.2*.075)
cfg['adaptation']=dict(mode="simulation only",parent="27116f1 policies/free_sac_56",algorithm="Cross-entropy search over actor first-layer bias",generations=5,candidates=12,episodes_per_candidate=7,selected="best1",seed=2601216)
(dst/'config_resolved.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True,sort_keys=False))
p=Path('config.yaml')
model=dst/'policy_final.zip'
load_policy(model,p,policy_config(read_yaml(p),p,model))
print('Loaded',model)
