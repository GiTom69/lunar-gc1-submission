import numpy as np

from lunar.data import data_root, load_split


def _fake_split(root, split="val"):
    rows = ["sample_id,terrain_id,tx_index,group,tx_row,tx_col,pl415,pl58,hm_row",
            "00001_00,00001,0,single,3,4,x,x,0",
            "00002_00,00002,0,single,5,6,x,x,1"]
    (root / f"{split}_index.csv").write_text("\n".join(rows) + "\n")
    np.save(root / f"{split}_hm.npy", np.arange(2 * 256 * 256, dtype=np.float32).reshape(2, 256, 256))
    pl = np.full((2, 256, 256), 100.0, np.float16)
    np.save(root / f"{split}_pl415.npy", pl)
    np.save(root / f"{split}_pl58.npy", pl + 10)
    mask = np.ones((2, 256, 256), np.uint8)
    mask[1, 0, 0] = 0
    packed = np.packbits(mask.reshape(2, -1), axis=1)
    np.save(root / f"{split}_mask415.npy", packed)
    np.save(root / f"{split}_mask58.npy", packed)


def test_data_root_reads_env(monkeypatch, tmp_path):
    monkeypatch.setenv("LUNAR_DATA", str(tmp_path))
    assert data_root() == tmp_path


def test_load_split_returns_aligned_maps(tmp_path):
    _fake_split(tmp_path)
    s = load_split("val", root=tmp_path)
    assert len(s) == 2
    hm, tx_rc, pl, mask = s.sample(1, "58")
    assert tx_rc == (5, 6)
    assert hm[0, 0] == 256 * 256  # second heightmap row
    assert pl.dtype == np.float32 and pl[0, 0] == 110.0
    assert mask.dtype == bool and not mask[0, 0] and mask[0, 1]
    assert list(s.terrain_ids) == ["00001", "00002"]
