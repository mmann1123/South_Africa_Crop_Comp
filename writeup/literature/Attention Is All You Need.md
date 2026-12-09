# Attention Is All You Need
**Citation:** Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, L., & Polosukhin, I. (2017). Attention Is All You Need. 31st Conference on Neural Information Processing Systems (NIPS 2017), Long Beach, CA, USA. arXiv:1706.03762. DOI: not found
**Key:** `vaswani2017`
**DOI status:** not found (none printed in the PDF; no DOI is expected for the NIPS proceedings version)
**PDF:** `Attention Is All You Need.pdf`
**PDF sha256:** `d87d482d5ae7960e`
**Status:** complete (text pages 1-9 read; attention-visualisation appendix figures not relied on)

## Type
Method paper (NLP, sequence transduction), with empirical benchmark on machine translation.

## Objectives
Replace recurrent and convolutional sequence models with attention alone. > "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely." (p. 1)

## Data
WMT 2014 English-German (about 4.5M sentence pairs) and English-French (36M sentences). > "We trained on the standard WMT 2014 English-German dataset consisting of about 4.5 million sentence pairs." (p. 7) Text, not remote sensing.

## Methods
Encoder-decoder with N = 6 layers, multi-head scaled dot-product attention (h = 8), position-wise feed-forward layers, residual connections with layer norm, and sinusoidal positional encodings. Adam with warm-up, dropout 0.1, label smoothing 0.1.
- Evaluation protocol: external benchmark test sets, newstest2014 for final results; newstest2013 as development set for ablations. > "These hyperparameters were chosen after experimentation on the development set." (p. 8) Beam size, length penalty and checkpoint averaging were chosen on the dev set. Test-set leakage into tuning: not indicated.
- Where preprocessing was fitted: byte-pair and word-piece vocabularies built on the training corpora (p. 7); details of what data they were fitted on are not given beyond "standard WMT 2014".
- Missing data: not addressed, apart from decoder masking of future positions (see SQ4).

## Key findings
- Results on translation. > "Our model achieves 28.4 BLEU on the WMT 2014 English-to-German translation task, improving over the existing best results, including ensembles, by over 2 BLEU." (p. 1). English-French: > "a new single-model state-of-the-art BLEU score of 41.0 after training for 3.5 days on eight GPUs" (p. 1). Table 2 (p. 8): base model 27.3 / 38.1 BLEU, big 28.4 / 41.0, at 3.3e18 and 2.3e19 training FLOPs for EN-DE.
- Self-attention gives constant path length between positions. Table 1 (p. 6): self-attention O(1) sequential operations and O(1) maximum path length; recurrent O(n) and O(n); layer cost O(n^2 d) against O(n d^2). > "self-attention layers are faster than recurrent layers when the sequence length n is smaller than the representation dimensionality d" (p. 6)
- Ablations (Table 3, p. 9, newstest2013). > "While single-head attention is 0.9 BLEU worse than the best setting, quality also drops off with too many heads." (p. 8). Learned and sinusoidal position encodings gave similar results: > "observe nearly identical results to the base model." (p. 9)
- Position information must be injected. > "Since our model contains no recurrence and no convolution, in order for the model to make use of the order of the sequence, we must inject some information about the relative or absolute position of the tokens in the sequence." (p. 5)

## Authors' stated limitations
Few. Dot-product compatibility may be too simple: > "This suggests that determining compatibility is not easy and that a more sophisticated compatibility function than dot product may be beneficial." (p. 9). Quadratic cost for long sequences: restricted attention is left for future work (p. 7).

## Silences
No variance across seeds or significance tests in the pages read. Nothing on tabular, geospatial, or irregularly sampled data. No robustness-to-missing-input tests.

## Question-specific extraction
### SQ1: How are model families compared, and on what held-out data?
- Transformer is compared with recurrent, convolutional and mixture-of-experts translation models, but most baseline numbers are taken from the literature, not retrained on identical inputs. > "Table 2 summarizes our results and compares our translation quality and training costs to other model architectures from the literature." (p. 8). Held out: newstest2014.
- Bearing on SQ1: silent for crop or remote sensing models (only a general precedent of comparing families)
### SQ2: Are in-region and out-of-region results both reported?
- Silent. Only dev (newstest2013) and test (newstest2014) are reported, from the same task and domain, with no shifted-domain test.
- Bearing on SQ2: silent
### SQ3: Aggregation level and training-set size
- Silent on aggregation. Training-set size is not varied; the two corpora differ in size, but are different tasks.
- Bearing on SQ3: silent
### SQ4: Observations missing at prediction time
- Silent for missing observations. The only masking is of future tokens in the decoder. > "We implement this inside of scaled dot-product attention by masking out (setting to -inf) all values in the input of the softmax which correspond to illegal connections." (p. 5). Positions are indices, with no irregular time steps. Sinusoidal encoding is said to possibly allow longer sequences: > "it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training." (p. 6) This is not tested.
- Bearing on SQ4: silent
### SQ5: Remedies for missing observations
- Silent. Dropout (0.1) and label smoothing are used as regularisation, not as remedies for missing inputs. > "dropout is very helpful in avoiding over-fitting." (p. 9)
- Bearing on SQ5: silent
## Caveats for citing this paper
Cite for the attention mechanism and architecture only. It says nothing about time series, irregular sampling, missing data or geospatial transfer, so any claim about those must come from other sources. No DOI is available for the NIPS version.
