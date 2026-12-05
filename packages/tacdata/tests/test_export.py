import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tacdata.export import generate


def test_export_roundtrip(tmp_path):
    root = generate(tmp_path / "ds", "local/test", 2, mode="privileged", split="fragile", cameras=())
    ds = LeRobotDataset("local/test", root=root)
    meta = pd.read_parquet(root / "meta" / "tacsim_episodes.parquet")
    assert ds.num_episodes == 2 and len(meta) == 2
    assert ds.num_frames == int(meta.n_frames.sum())
    x = ds[0]
    assert x["observation.tactile"].shape == (72,) and x["action"].shape == (7,) and x["phase"].shape == (2,)
    assert "tray" in x["task"]
