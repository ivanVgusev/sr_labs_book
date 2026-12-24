"""Маленький протокол и кеш для проверок без WAV и GPU."""

import copy
from pathlib import Path

import numpy as np
import torch
import yaml

from modernization.common import PIPELINE, digest, file_hash
from extract_embeddings import extraction_signature
from model import EnhancementMLP
from project import code_version, conditions, load_config, write_json
from train import save_checkpoint


def fixture(root):
    root = root.resolve()
    config = copy.deepcopy(load_config(PIPELINE / 'config.yaml'))
    config['paths'] = {key: str(root / key) for key in config['paths']}
    config['augmentation'].update(snr_db=[5, 0], reverb=False, combined_reverb_noise=False)
    config['model'].update(blocks=1, hidden_multiplier=1)
    config['training'].update(batch_size=4, validation_batch_size=16)
    config['resnet']['source_training_verified'] = True
    yaml_path = root / 'config.yaml'
    yaml_path.write_text(yaml.safe_dump(config), encoding='utf-8')
    Path(config['paths']['weights']).write_bytes(b'synthetic test weights')
    manifest = {'records': {}, 'trials': {}, 'conditions': conditions(config),
                'preparation': {key: config[key] for key in ('paths', 'protocol', 'augmentation')}}
    for split in ('train', 'validation', 'test'):
        records = [
            {'id': f'{split}/{speaker}/{sample}', 'speaker': f'{split}/{speaker}',
             'sha256': f'{split}-{speaker}-{sample}', 'samples': 16}
            for speaker in range(3) for sample in range(3)
        ]
        manifest['records'][split] = records
        if split != 'train':
            manifest['trials'][split] = [
                {'left': left['id'], 'right': right['id'], 'label': int(left['speaker'] == right['speaker'])}
                for index, left in enumerate(records) for right in records[index + 1:]
            ]
    manifest['fingerprint'] = digest(manifest)
    write_json(Path(config['paths']['splits']) / 'manifest.json', manifest)
    signature = extraction_signature(config, manifest)
    signature['torch'] = str(signature['torch'])
    checksums = {}
    rng = np.random.default_rng(42)
    for split, records in manifest['records'].items():
        directory = Path(config['paths']['embeddings']) / split
        directory.mkdir(parents=True)
        basis = np.repeat(rng.normal(size=(3, 512)), 3, axis=0)
        data = np.stack([basis + rng.normal(size=basis.shape) * scale for scale in (.6, 1, 1.4)], axis=1)
        data = (data / np.linalg.norm(data, axis=-1, keepdims=True)).astype('float32')
        np.save(directory / 'embeddings.npy', data)
        (directory / 'augmentation.jsonl').touch()
        checksum = file_hash(directory / 'embeddings.npy')
        checksums[split] = checksum
        write_json(directory / 'metadata.json', {'signature': signature, 'ids': [record['id'] for record in records],
                   'conditions': conditions(config), 'shape': list(data.shape), 'embeddings_sha256': checksum,
                   'augmentation_sha256': file_hash(directory / 'augmentation.jsonl')})
    for seed in config['training']['seeds']:
        torch.manual_seed(seed)
        source = Path(config['paths']['checkpoints']) / 'vox1-alpha-v1' / f'vmf_seed{seed}'
        write_json(source / 'status.json', {'state': 'completed'})
        checkpoint_config = copy.deepcopy(config)
        checkpoint_config['resnet']['source_training_verified'] = False
        model = EnhancementMLP(config['resnet']['dimension'], **config['model'])
        save_checkpoint(source / 'best.pt', {'config': checkpoint_config, 'model': model.state_dict(),
                        'manifest': manifest['fingerprint'], 'extraction': signature, 'code_version': code_version(),
                        'loss_name': 'vmf', 'seed': seed, 'data': {split: checksums[split]
                                                                 for split in ('train', 'validation')}})
    return yaml_path
