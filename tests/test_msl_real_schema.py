from pathlib import Path
import numpy as np
import pytest
from scripts.live_sources import load_msl, load_mosl, MSL, MOSL


def test_msl_schema(tmp_path):
    folder = tmp_path / MSL / 'MSL-DataSet'
    folder.mkdir(parents=True)
    (folder / 'videos').mkdir()
    (folder / 'keypoints').mkdir()
    (folder / 'videos/v1.mp4').write_bytes(b'test fixture only')
    np.save(folder / 'keypoints/v1.npy', np.ones((3,75,3), dtype=np.float32))
    (folder / 'metadata.csv').write_text('video_ID,video_path,annotation_path,keypoint_path,text\nv1,MSL-DataSet\\videos\\v1.mp4,,MSL-DataSet\\keypoints\\v1.npy,مرحبا\n', encoding='utf8')
    result = load_msl(folder.parent, tmp_path)
    assert result.arabic_label.tolist() == ['مرحبا']
    assert result.signer_id.tolist() == ['']
    assert result.landmark_path.iloc[0].endswith('v1.npy')
    np.save(folder / 'keypoints/v1.npy', np.ones((3,74,3)))
    with pytest.raises(ValueError):
        load_msl(folder.parent, tmp_path)


def test_mosl_schema(tmp_path):
    folder = tmp_path / MOSL
    folder.mkdir()
    (folder / 'numbers.csv').write_text('video_name;sign_label;signer_id;file_path\n5;5;signer_1;/content/drive/5.mp4\n', encoding='utf8')
    with pytest.raises(ValueError):
        load_mosl(folder, tmp_path)
    (folder / '5.mp4').write_bytes(b'test fixture only')
    result = load_mosl(folder, tmp_path)
    assert result.arabic_label.tolist() == ['5']
    assert result.signer_id.tolist() == ['signer_1']
