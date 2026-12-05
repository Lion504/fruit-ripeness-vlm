# Photo credits for the v1.1.0 fruit-naming add-on

The v1.1.0 fruit-naming add-on was trained with look-alike photos from Open Images and iNaturalist, among other sources.
The photos themselves are not published here (and not in the add-on file); these two lists credit the photos that were
actually in the training list of v1.1.0 (`pass1_extra_r41b.csv`, see `code/lookalike/README.md`). I filtered the full
download lists to those photos.

| File | Photos | Columns |
| --- | --- | --- |
| `inaturalist.csv` | 1,017 | `photo_id`, `observation_id`, `class` (what I searched for), `taxon`, `licence` (iNaturalist code), `credit_as_shown` (the credit text iNaturalist gives for the photo), `observer` (iNaturalist login), `observation_url`, `photo_url` |
| `openimages.csv` | 1,875 | `image_id` (Open Images id), `class` (the label I selected it by), `licence` (licence URL), `author` (as shown by Open Images), `author_profile_url`, `source_page_url` (the Flickr page) |

Licences:

- iNaturalist (research-grade observations, each photo under its own licence): 867 CC BY-NC (`cc-by-nc`), 107 CC BY
  (`cc-by`), 28 CC0 (`cc0`), 15 CC BY-SA (`cc-by-sa`). The photos were downloaded on 4 December 2026 through the public
  API; the licence and credit are as the API returned them on that day, and the observation page is the authority if
  something changed.
- Open Images V7: all 1,875 photos are CC BY 2.0 (only photos with that licence were used); the annotations are CC BY 4.0.

The other photos of the training list come from datasets credited in `REPORT.md` (Packeat, FruitNet, Fruits-360,
ParsaVictor, COCO and others); their licences are those of the datasets. The 15 CC BY-SA iNaturalist photos are counted in
the ShareAlike paragraph of the licence section in `REPORT.md`.

There are no local file paths in these lists. The photo id is the iNaturalist photo number or the Open Images image id.
