from PIL import Image

from modules.images import FilenameGenerator


def test_hasprompt_handles_none_prompt():
    fg = FilenameGenerator(p=None, seed=0, prompt=None, image=Image.new("RGB", (1, 1)))
    assert fg.hasprompt("cat|dog") is None

    fg_no_prompt = FilenameGenerator(p=object(), seed=0, prompt=None, image=Image.new("RGB", (1, 1)))
    assert fg_no_prompt.hasprompt("cat|dog") is None

    fg_match = FilenameGenerator(p=object(), seed=0, prompt="A Cat", image=Image.new("RGB", (1, 1)))
    assert fg_match.hasprompt("cat|dog") == "cat"
