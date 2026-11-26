import yaml
with open('/home/zeng/datasets/aodraw/data.yaml', 'r') as f:
    data = yaml.safe_load(f)
data['names'] = {i: name for i, name in enumerate(data['names'].values())}
with open('/home/zeng/datasets/aodraw/data.yaml', 'w') as f:
    yaml.dump(data, f, default_flow_style=False)