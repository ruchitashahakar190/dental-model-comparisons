"""Serialize already-frozen inventory scorer outputs for pickle-free audit."""
import json
from .audit_experiment import frozen_cases
from .geometry_config import L


def main():
    rows=[{'dataset':dataset,**case} for dataset in ['DENTEX','AKUDENTAL','UFBA425','OPG250']
        for case in frozen_cases(dataset) if case['role']=='test']
    (L/'results/geometry/frozen_inventory_inputs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print('Serialized frozen inventory inputs',len(rows))


if __name__=='__main__':main()
