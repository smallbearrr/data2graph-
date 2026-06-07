# Source Summary

## Source

- Saved page author: `slandarer`
- Saved page URL: `https://zhuanlan.zhihu.com/p/670396774`
- Published in page metadata: `2023-12-04T15:22:03Z`
- Updated in page metadata: `2024-04-18T17:08:03Z`
- Saved page topic: top-journal paper figure palettes with RGB and HEX labels, phase 1
- Local artifact: saved HTML plus associated image folder under the current repo

## What The Article States

- The author says they previously published a paper-figure palette post, later scraped thousands of top-journal figures with MATLAB, and then wrote a quick extractor that samples colors from figure images and annotates RGB plus HEX on the original image.
- The post explicitly says the examples come from `PNAS`, `Nature`, and `Science`.
- The post briefly documents the tool interaction:
  select an image, left-click to sample, right-click to undo, press `s` to finish, then save output into a `result/` folder next to the image.

## What This Skill Preserves

- A reference-first skill for manuscript figure palette selection.
- A curated catalog of sampled palettes from the saved article images.
- Practical rules for adapting those palettes to charts, schematics, and multi-panel figures.

## Extraction Notes

- The saved page exposes the article text directly in the HTML, so the source summary is taken from the page itself.
- The article body includes `35` figure images matching the `v2-*1440w` pattern.
- The palette catalog in this skill is built from sampled colors in those saved images, with near-white and low-saturation pixels filtered before choosing representative accents.

## Limits

- The original MATLAB code is described but not included in the saved article.
- Many original RGB and HEX labels appear inside the images, not as clean HTML text.
- The catalog therefore stores sampled approximations from the saved images, not OCR-perfect copies of the author's labels.
- Use the local palette IDs and source image file names as provenance inside this skill.
