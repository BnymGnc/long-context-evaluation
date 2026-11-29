# Source and license notes

## Natural Questions and the pilot passages

The three pilot question records come from the validation split of [Google Natural Questions](https://ai.google.com/research/NaturalQuestions/download), via the [dataset mirror](https://huggingface.co/datasets/google-research-datasets/natural_questions). Cite Kwiatkowski et al. (2019), [Natural Questions: A Benchmark for Question Answering Research](https://aclanthology.org/Q19-1026/). Google releases the corpus under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). The Natural Questions excerpts and their adaptations in `data/pilot_cards.json` and `archive/data/smoke_contexts.jsonl` are provided under those terms.

The pilot selects three records, extracts annotated passages, removes HTML markup, normalizes whitespace and punctuation spacing, and adds answer aliases and locally written filler text. These passages are attributed to the Wikipedia contributors of the revisions identified in `data/pilot_cards.json`. The revision history links below identify the articles and their contributors:

- [List of Nobel laureates in Physics, revision 838175212](https://en.wikipedia.org/w/index.php?title=List_of_Nobel_laureates_in_Physics&oldid=838175212)
- [Governor-General of India, revision 833230854](https://en.wikipedia.org/w/index.php?title=Governor-General_of_India&oldid=833230854)
- [The Sleeping Beauty (ballet), revision 820890862](https://en.wikipedia.org/w/index.php?title=The_Sleeping_Beauty_(ballet)&oldid=820890862)

The repeated filler is an engineering fixture. It does not represent the screened Wikipedia distractors planned for the main study.

## Qwen tokenizer and runtime

`data/tokenizer.json` is the unmodified tokenizer distributed by the Qwen team in [Qwen2.5-7B-Instruct, revision a09a35458c702b33eeacc393d103063234e8bc28](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/a09a35458c702b33eeacc393d103063234e8bc28). It is distributed under Apache License 2.0. See the upstream license copy in [data/QWEN-TOKENIZER-LICENSE.txt](data/QWEN-TOKENIZER-LICENSE.txt). The file contains tokenizer data only.

The first feasibility outputs in results/ were generated locally with [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) and [llama.cpp](https://github.com/ggml-org/llama.cpp). They are one-question engineering checks. The checkpoint and input fingerprint are in run_metadata.json. Model weights and runtime binaries are not redistributed in this repository.


## Wikipedia distractor candidates

The candidate collector uses the [MediaWiki revisions API](https://www.mediawiki.org/wiki/API:Revisions) and [parsing API](https://www.mediawiki.org/wiki/API:Parsing_wikitext) to select and extract dated English Wikipedia revisions. The [screening summary](results/wikipedia_candidate_screen.json) links to all nine revisions for attribution. English Wikipedia text is available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) where applicable. The screening summary contains counts and source metadata. Candidate paragraph text stays in the local working directory.

The 42-row engineering run used [Qwen2.5-7B-Instruct-GGUF at revision bb5d59e](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/tree/bb5d59e06d9551d752d08b292a50eb208b07ab1f). The raw outputs and runtime metadata are in results/qwen7b_pilot42.

## Main and transfer inputs

The offline main-pool screen reads the [English Wikipedia 20231101.en snapshot](https://huggingface.co/datasets/wikimedia/wikipedia/tree/ad5752b/20231101.en). The repository includes aggregate screening counts. Main context text stays in the local working directory.

The [LongBench NarrativeQA test split](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672) supplies the transfer pairs. Its document text stays in the local working directory. Transfer lengths also use the [Mistral v0.3 tokenizer](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/tree/c170c708c41dac9275d15a8fff4eca08d52bab71).
