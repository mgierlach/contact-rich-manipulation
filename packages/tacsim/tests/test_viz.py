import numpy as np
from tacsim.viz import pad_image


def test_pad_image_highlights_loaded_taxel():
    tac = np.zeros((3, 4, 3)); tac[0, 2, 1] = 5.0
    img = np.asarray(pad_image(tac, f_max=5.0, cell=20))
    loaded, empty = img[2 * 20 + 10, 1 * 20 + 10], img[10, 10]
    assert loaded.sum() < empty.sum()          # darker = more force
