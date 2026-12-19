"""Prepare common isolated ASL signs and train an English-output model locally."""

import argparse
import io
import json
import ntpath
import os
import time
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile, TemporaryDirectory

import pandas as pd
import numpy as np
from remotezip import RemoteIOError, RemoteZip

from ai.preprocessing.corpus import MANIFESTS, RAW
from ai.training.run import RUNS
from models.training import label_catalog, manifest, split_protocol, verify_sources, video_path
from scripts.prepare_dataset import digest
from scripts.pretrained import WEIGHTS, verify as verify_backbone
from vision.acquisition import clip, probe

URL = 'https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip'
LICENSE = 'https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/'
SOURCE = 'ASL-Citizen'
CORE_SIGNS = {'HELLO': 'hello', 'THANKYOU': 'thank you', 'YES': 'yes', 'NO': 'no', 'HELP': 'help'}
EXTRA_SIGNS = {
    'PLEASE': 'please', 'SORRY': 'sorry', 'WATER': 'water', 'FOOD': 'food',
    'EAT': 'eat', 'DRINK': 'drink', 'HOME': 'home', 'FAMILY': 'family',
    'FRIEND': 'friend', 'GOOD': 'good', 'BAD': 'bad', 'LOVE': 'love',
    'STOP': 'stop', 'GO': 'go', 'COME': 'come',
}
SIGNS = {**CORE_SIGNS, **EXTRA_SIGNS}
NAME = 'asl_citizen_everyday_v1'
MAX_VIDEO_BYTES = 30 * 1024 * 1024


def rows_from_archive(archive):
    rows = []
    for split in ('train', 'val', 'test'):
        table = pd.read_csv(io.BytesIO(archive.read(f'ASL_Citizen/splits/{split}.csv')),
                            dtype=str, keep_default_na=False)
        if not {'Participant ID', 'Video file', 'Gloss'}.issubset(table.columns):
            raise ValueError('ASL Citizen metadata columns missing')
        for item in table[table.Gloss.isin(SIGNS)].to_dict('records'):
            filename, signer, gloss = item['Video file'], item['Participant ID'], item['Gloss']
            path = PurePosixPath(filename)
            if (not filename or path.name != filename or '\\' in filename or ':' in filename
                    or path.suffix.lower() != '.mp4' or not signer):
                raise ValueError('Invalid ASL Citizen video name or participant')
            member = 'ASL_Citizen/videos/' + filename
            info = archive.getinfo(member)
            if info.is_dir() or info.file_size <= 0 or info.file_size > MAX_VIDEO_BYTES:
                raise ValueError('Invalid ASL Citizen video size')
            rows.append((split, filename, signer, gloss, member, info))
    if len({row[1] for row in rows}) != len(rows):
        raise ValueError('Duplicate ASL Citizen video across partitions')
    selected = {}
    for sign, gloss in SIGNS.items():
        sufficient = all(
            len({row[2] for row in rows if row[0] == split and row[3] == sign})
            >= (8 if split == 'train' else 2)
            for split in ('train', 'val', 'test')
        )
        if not sufficient and sign in CORE_SIGNS:
            raise ValueError(f'Insufficient ASL Citizen participants for {sign}')
        if sufficient:
            selected[sign] = gloss
    if not any(sign in selected for sign in EXTRA_SIGNS):
        raise ValueError('No additional everyday ASL signs have enough participants')
    signer_splits = {}
    for split, _, signer, _, _, _ in rows:
        if signer in signer_splits and signer_splits[signer] != split:
            raise ValueError('ASL Citizen participant present in multiple partitions')
        signer_splits[signer] = split
    return [row for row in rows if row[3] in selected], selected


def crc32(path):
    value = 0
    with path.open('rb') as file:
        while block := file.read(1024 * 1024):
            value = zlib.crc32(block, value)
    return value & 0xffffffff


def acquire_clip(archive, member, info, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.is_symlink() or path.stat().st_size != info.file_size or crc32(path) != info.CRC:
            raise ValueError(f'Existing ASL video differs: {path}')
        return
    temporary = None
    try:
        with archive.open(member) as source, NamedTemporaryFile(dir=path.parent, delete=False) as target:
            temporary = Path(target.name)
            size = 0
            while block := source.read(1024 * 1024):
                size += len(block)
                if size > info.file_size or size > MAX_VIDEO_BYTES:
                    raise ValueError('ASL video exceeds its advertised size')
                target.write(block)
        if size != info.file_size or crc32(temporary) != info.CRC:
            raise ValueError('ASL video is incomplete')
        # Do not replace files created while downloading.
        try:
            os.link(temporary, path)
        except OSError:
            with temporary.open('rb') as source, path.open('xb') as target:
                try:
                    import shutil
                    shutil.copyfileobj(source, target)
                except OSError:
                    target.close()
                    path.unlink(missing_ok=True)
                    raise
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def prepare(raw=RAW, output=MANIFESTS, archive_class=RemoteZip):
    folder = raw / 'asl-citizen' / 'clips'
    with archive_class(URL, timeout=60) as archive:
        selected, signs = rows_from_archive(archive)
        skipped_signs = [gloss for sign, gloss in EXTRA_SIGNS.items() if sign not in signs]
        if skipped_signs:
            print('Unavailable signs skipped:', ', '.join(skipped_signs), flush=True)
        size = sum(row[5].file_size for row in selected)
        print(f'ASL Citizen: {len(selected)} videos, approximately {size / 1024**2:.0f} MiB extracted.', flush=True)
        catalog, skipped = [], 0
        for index, (split, filename, signer, sign, member, info) in enumerate(selected, 1):
            path = folder / filename
            for attempt in range(4):
                try:
                    acquire_clip(archive, member, info, path)
                    break
                except RemoteIOError as exc:
                    if attempt == 3:
                        raise OSError(
                            f'ASL download interrupted at {index}/{len(selected)}. '
                            'Check the network and rerun prepare-asl; verified clips are reused.'
                        ) from exc
                    delay = 2 ** (attempt + 1)
                    print(f'ASL network interruption at {index}/{len(selected)}; '
                          f'retrying in {delay}s ({attempt + 1}/3).', flush=True)
                    time.sleep(delay)
            try:
                duration, fps = probe(path)
                if not 1 / fps < duration <= 12:
                    raise ValueError('Unsupported video duration')
            except (OSError, ValueError):
                skipped += 1
                print(f'Skipped an unreadable or too-long {sign} video ({split}).', flush=True)
                continue
            catalog.append(dict(video_path=path.resolve().relative_to(raw.resolve()).as_posix(),
                                sign_id='asl_' + sign.lower(), gloss=signs[sign],
                                arabic_label='', darija_label='', signer_id=signer,
                                dataset_source=SOURCE, split=split, sha256=digest(path),
                                duration=duration, fps=fps))
            if index % 20 == 0 or index == len(selected):
                print(f'ASL videos prepared: {index}/{len(selected)}', flush=True)
    print('Excluded unsupported videos:', skipped, flush=True)
    if not catalog:
        raise ValueError('No readable ASL videos')
    valid = pd.DataFrame(catalog)
    ready = {}
    for split in ('train', 'val', 'test'):
        for sign, gloss in signs.items():
            group = valid[(valid.split == split) & (valid.sign_id == 'asl_' + sign.lower())]
            ready.setdefault(sign, True)
            ready[sign] &= group.signer_id.nunique() >= (5 if split == 'train' else 2)
    for sign in CORE_SIGNS:
        if not ready[sign]:
            raise ValueError(f'Insufficient valid ASL signers for {sign}')
    signs = {sign: gloss for sign, gloss in signs.items() if ready[sign]}
    if not any(sign in signs for sign in EXTRA_SIGNS):
        raise ValueError('No additional everyday ASL signs have enough valid videos')
    valid = valid[valid.sign_id.isin({'asl_' + sign.lower() for sign in signs})]
    output.mkdir(parents=True, exist_ok=True)
    destination = output / (NAME + '.csv')
    with TemporaryDirectory(dir=output) as temporary:
        candidate = Path(temporary) / destination.name
        valid.to_csv(candidate, index=False)
        table = manifest(candidate)
        if destination.exists():
            if destination.read_bytes() != candidate.read_bytes():
                raise ValueError(f'Existing manifest differs: {destination}')
        else:
            candidate.replace(destination)
    print('ASL participant-independent splits:', table.groupby('split').size().to_dict(), flush=True)
    print('Words:', ', '.join(signs.values()), flush=True)
    return destination


def train():
    from ai.recognition.calibration import ready_for_live
    from ai.training.run import train as train_run

    path = MANIFESTS / (NAME + '.csv')
    if not path.is_file():
        raise ValueError('Run pipeline.cmd prepare-asl --accept-research-license first.')
    table = manifest(path)
    if not table.dataset_source.eq(SOURCE).all():
        raise ValueError('Unexpected ASL manifest source')
    verify_sources(table, RAW)
    weights = verify_backbone(WEIGHTS)
    run = 'hand2ear_asl_' + digest(path)[:16] + '_' + weights[:8]
    complete = RUNS / run / 'complete.json'
    if complete.exists():
        info = json.loads(complete.read_text(encoding='utf8'))
        if (info.get('sha256') != digest(path) or info.get('kind') != 'cnn_lstm_transfer'
                or info.get('backbone_sha256') != weights or info.get('source_language') != 'english'
                or digest(complete.parent / info['file']) != info['checksum']):
            raise ValueError('Existing ASL model does not match this experiment')
        print('ASL model already trained:', run, flush=True)
        if not ready_for_live(info):
            print('Validation too weak for live use. Try pipeline.cmd train-asl-landmarks.', flush=True)
        return
    train_run(run, NAME, 'cnn_lstm_transfer', batch=4, backbone_weights=WEIGHTS)
    info = json.loads(complete.read_text(encoding='utf8'))
    if ready_for_live(info):
        print('ASL model ready:', run, flush=True)
    else:
        print('ASL model trained but validation is too weak for live use:', run, flush=True)
        print('Try pipeline.cmd train-asl-landmarks.', flush=True)


def train_landmarks(dataset=NAME):
    """Train a new model using train/validation clips; do not open the test clips."""
    from ai.computer_vision.landmarks import DIM, N
    from ai.recognition.networks import STEPS, encode
    from ai.training.asl_landmarks import fit
    from ai.training.device import configure

    from scripts.asl_personal import PERSONAL_NAME, PERSONAL_SOURCE

    path = MANIFESTS / (dataset + '.csv')
    if not path.is_file():
        raise ValueError('Prepare the ASL manifest before training.')
    table = manifest(path)
    expected_sources = {SOURCE} if dataset == NAME else {SOURCE, PERSONAL_SOURCE}
    if dataset not in (NAME, PERSONAL_NAME) or set(table.dataset_source) != expected_sources or split_protocol(table) != 'signer_independent':
        raise ValueError('ASL Citizen with signer-independent splits is required')
    checksum = digest(path)
    run = 'hand2ear_landmarks_' + checksum[:16] + ('_personal_v1' if dataset == PERSONAL_NAME else '_v3')
    destination = RUNS / run
    completed = destination / 'complete.json'
    if completed.is_file():
        info = json.loads(completed.read_text(encoding='utf8'))
        if (info.get('sha256') != checksum or info.get('kind') != 'asl_landmarks'
                or info.get('source_language') != 'english' or info.get('file') != 'recognition.keras'
                or digest(destination / 'recognition.keras') != info.get('checksum')):
            raise ValueError('Existing landmark model does not match this experiment')
        print('Landmark model already trained:', run, flush=True)
        return
    if destination.exists():
        raise ValueError(f'Incomplete model folder already exists: {destination}')
    source = table[table.split.isin(['train', 'val'])]
    verify_sources(source, RAW)
    catalog = label_catalog(table)
    labels = {entry['sign_id']: i for i, entry in enumerate(catalog)}
    configure()
    targets = source.sign_id.map(labels).to_numpy()
    splits, groups = source.split.to_numpy(), source.signer_id.to_numpy()
    cache = RAW / 'asl-citizen' / ('landmarks_' + checksum[:16] + '.npz')
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as stored:
            features = stored['features']
        if features.shape != (len(source), STEPS, DIM) or not np.isfinite(features).all():
            raise ValueError('Cached ASL landmarks are invalid; remove the cache file and retry')
        print('Reusing extracted ASL train/validation landmarks.', flush=True)
    else:
        features = []
        print('Extracting body and hand landmarks from train/validation videos only...', flush=True)
        for index, row in enumerate(source.itertuples(index=False), 1):
            items = clip(video_path(row.video_path, RAW), 256, 12)
            features.append(encode(items, 'asl_landmarks')['points'])
            if index % 10 == 0 or index == len(source):
                print(f'Landmark videos: {index}/{len(source)}', flush=True)
        features = np.stack(features)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=cache.parent, suffix='.npz', delete=False) as temporary:
            candidate = Path(temporary.name)
            np.savez_compressed(temporary, features=features)
        try:
            candidate.replace(cache)
        finally:
            candidate.unlink(missing_ok=True)
    training, validation = splits == 'train', splits == 'val'
    val_hands = features[validation, :, 3 * N + 33:3 * N + 75].any(axis=(1, 2))
    if not val_hands.any():
        raise ValueError('No hands detected in validation videos; model not activated')
    model, calibration = fit(features[training], targets[training],
                             features[validation][val_hands], targets[validation][val_hands],
                             len(catalog), train_groups=groups[training])
    print('Validation (known signs; not the test set):', calibration, flush=True)
    print('Validation videos without hand landmarks:', int((~val_hands).sum()), flush=True)
    if (dataset == NAME and calibration.get('feature_bins') == STEPS and calibration.get('regularization_c') == 1.0
            and (RUNS / ('hand2ear_landmarks_' + checksum[:16] + '_v2') / 'complete.json').is_file()):
        print('No training-side improvement over the existing landmark model; '
              'no duplicate model was saved.', flush=True)
        return
    from ai.recognition.calibration import ready_for_live
    if not ready_for_live({'source_language': 'english', 'dataset_sources': sorted(expected_sources),
                           'validation_calibration': calibration}):
        raise ValueError('Validation is too weak to activate this model; the old model remains unchanged')
    RUNS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=RUNS, prefix='.landmarks-') as temporary:
        stage = Path(temporary) / run
        stage.mkdir()
        model_file = stage / 'recognition.keras'
        model.save(model_file)
        info = dict(run=run, kind='asl_landmarks', dataset=dataset, sha256=checksum,
                    file=model_file.name, checksum=digest(model_file), source_language='english',
                    dataset_sources=sorted(expected_sources), split_protocol='signer_independent', classes=catalog,
                    feature_version='shoulder_normalized_v1', training_algorithm='logistic_regression_temporal_pool_cv',
                    confidence_threshold=calibration['threshold'], validation_calibration=calibration,
                    validation_no_hand=int((~val_hands).sum()))
        (stage / 'complete.json').write_text(json.dumps(info, ensure_ascii=False), encoding='utf8')
        stage.rename(destination)
    print('Experimental landmark model ready:', run, flush=True)
    print('Run pipeline.cmd ' + ('evaluate-asl-personal' if dataset == PERSONAL_NAME else 'evaluate-asl')
          + ' once to assess the held-out signers.', flush=True)


def evaluate(dataset=NAME):
    from ai.evaluation.report import evaluate as evaluate_run
    from ai.recognition.calibration import ready_for_live
    from ai.recognition.inference import models

    model = next((item for item in models() if item.get('source_language') == 'english'
                  and item.get('dataset') == dataset and SOURCE in item.get('dataset_sources', [])
                  and ready_for_live(item)), None)
    if not model:
        raise ValueError('No usable model for the current ASL dataset. '
                         'Train the landmark model and check its validation result.')
    print('Evaluating held-out ASL signers:', model['run'], flush=True)
    result = evaluate_run(model['run'])
    rejected = sum(row[-1] for row in result['matrix'])
    print(f"Test videos: {result['samples']} | accuracy: {100 * result['accuracy']:.1f}% | "
          f"rejected: {rejected} | test signers: {result['signers']}", flush=True)
    if result['accuracy'] < 0.5:
        print('Held-out accuracy is too low for automatic live deployment.', flush=True)
    print('Report: artifacts/models/studio/' + model['run'] + '/metrics.json', flush=True)


def diagnose():
    """Inspect the validation partition without changing the model or using test clips."""
    from ai.recognition.inference import load, models, recognize
    from ai.recognition.networks import encode

    info = next((item for item in models() if item.get('source_language') == 'english'
                 and SOURCE in item.get('dataset_sources', [])), None)
    if not info:
        raise ValueError('No completed ASL model. Run pipeline.cmd train-asl first.')
    path = MANIFESTS / (info['dataset'] + '.csv')
    if digest(path) != info['sha256']:
        raise ValueError('The model manifest has changed')
    rows = manifest(path)
    rows = rows[rows.split == 'val']
    verify_sources(rows, RAW)
    info, model = load(info['run'])
    statuses, correct, total = Counter(), Counter(), Counter()
    guesses = {}
    confidence = []
    for row in rows.itertuples():
        items = clip(video_path(row.video_path, RAW), 256, 12)
        inputs = encode(items, info['kind'])
        scores = np.asarray(model({k: v[None] for k, v in inputs.items()}, training=False).numpy()[0])
        if not np.isfinite(scores).all() or len(scores) != len(info['classes']):
            raise ValueError('Invalid model scores')
        predicted = info['classes'][int(np.argmax(scores))]['sign_id']
        total[row.sign_id] += 1
        correct[row.sign_id] += int(predicted == row.sign_id)
        guesses.setdefault(row.sign_id, Counter())[predicted] += 1
        confidence.append(float(np.max(scores)))
        result = recognize(items, info['run'], 'english', translate_output=False)
        statuses[result['status']] += 1
    print('VALIDATION ONLY - model:', info['run'], flush=True)
    print(f"Unfiltered top-1: {sum(correct.values())}/{len(rows)} "
          f"({100 * sum(correct.values()) / len(rows):.1f}%)", flush=True)
    print('Decision counts:', dict(statuses), flush=True)
    print(f"Confidence min/mean/max: {min(confidence):.3f} / {np.mean(confidence):.3f} / {max(confidence):.3f}", flush=True)
    print('Threshold:', info.get('confidence_threshold', 0.8),
          '| validation-calibrated:', info.get('validation_calibration', {}).get('calibrated', False), flush=True)
    names = {entry['sign_id']: entry['gloss'] for entry in info['classes']}
    print('Raw top-1 per sign:', ', '.join(f'{names[name]} {correct[name]}/{total[name]}'
                                          for name in sorted(total)), flush=True)
    for expected in sorted(total):
        ranked = ', '.join(f'{names.get(predicted, predicted)} {count}'
                           for predicted, count in guesses[expected].most_common())
        print(f'  Expected {names.get(expected, expected)} -> {ranked}', flush=True)
    print('Unfiltered scores are diagnostic guesses, not validated translations.', flush=True)


def sample():
    table = manifest(MANIFESTS / (NAME + '.csv'))
    rows = table[table.split.eq('test')].sort_values('video_path').drop_duplicates('sign_id')
    if rows.empty:
        raise ValueError('No test videos available')
    root = os.environ.get('HAND2EAR_HOST_ROOT', '')
    for row in rows.sort_values('gloss').itertuples():
        print('Expected English word:', row.gloss)
        print('Video:', ntpath.join(root, 'data', 'raw', row.video_path.replace('/', '\\')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('prepare', 'train', 'train-landmarks', 'evaluate', 'diagnose', 'sample',
                                          'prepare-personal', 'train-personal', 'evaluate-personal'))
    parser.add_argument('--accept-research-license', action='store_true')
    args = parser.parse_args()
    try:
        if args.stage == 'prepare':
            if not args.accept_research_license:
                raise ValueError('Read the non-commercial research license first: ' + LICENSE)
            prepare()
        elif args.stage == 'prepare-personal':
            from scripts.asl_personal import prepare as prepare_personal
            prepare_personal()
        elif args.stage == 'train-personal':
            from scripts.asl_personal import PERSONAL_NAME
            train_landmarks(PERSONAL_NAME)
        elif args.stage == 'evaluate-personal':
            from scripts.asl_personal import PERSONAL_NAME
            evaluate(PERSONAL_NAME)
        else:
            {'train': train, 'train-landmarks': train_landmarks, 'evaluate': evaluate,
             'diagnose': diagnose, 'sample': sample}[args.stage]()
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Hand2Ear stopped: {error}\n')


if __name__ == '__main__':
    main()
