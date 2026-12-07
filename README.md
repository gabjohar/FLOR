# FLOR

**Florilegium of Latent Operations and Representations.** A set of computational
poetics tools that use the internals of a language model as poetic material.
The pieces are generated in Python with
[TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) and
drawn by a pen plotter.

![The Cloud of Unknowing: GPT-2 small's reading of "The Dry Salvages" by T.S. Eliot](specimens/cloud-of-unknowing/cloud-of-unknowing.png)

## The Cloud of Unknowing

Six lines from T. S. Eliot's "The Dry Salvages" are printed with the two words
GPT-2 small most expected at each position. Those top predictions are stacked above the original poem.


## Running it

```bash
pip install -e .

# rebuild a page from its saved predictions (no model needed)
python scripts/make_cloud_of_unknowing.py --name dry_salvages_v-occupation

# run the model again for that passage
python scripts/make_cloud_of_unknowing.py --name dry_salvages_v-occupation --refresh
```

The first run downloads GPT-2 small.


## Attribution
Gabrielle Benabdallah, 2026. 
Developed with the help of AI coding tools.

## License

MIT for the code. *Four Quartets* remains in copyright; the passage in
`source_texts/` is quoted for research purposes only.
