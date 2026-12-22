# Third-Party Notices

This repository includes code adapted from and evaluation fixtures derived from the following third-party projects:

## 1. `mlx-vlm` (MIT License)

Weight-key mapping conventions and FP8 block-scale rounding in `src/mlx_paged_moe/repack.py` are adapted to match `mlx-vlm`'s `mistral5` implementation (pinned at commit `3786ac2fe3112c4e424bcfde8126ab1b061a898f`, `https://github.com/Blaizzy/mlx-vlm`).

`mlx-vlm` is distributed under the MIT License:
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: the copyright notice and permission notice shall be included in all copies or substantial portions of the Software.

## 2. GSM8K (`openai/grade-school-math`, MIT License)

`results/gsm8k_first10.json` and `results/gsm8k_first20.json` redistribute the first 10 and 20 test questions and reference numeric answers from OpenAI's GSM8K dataset (`https://github.com/openai/grade-school-math`), distributed under the MIT License:
> Copyright (c) 2021 OpenAI. Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: the copyright notice and permission notice shall be included in all copies or substantial portions of the Software.

## 3. Model Weights (Not Redistributed)

No model weights are included in this repository. `mistralai/NemoChonk-Nano-95B-A7B-Preview` weights downloaded by `mlx-paged-moe pack` are governed by their separate license terms on Hugging Face (`https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview`).
