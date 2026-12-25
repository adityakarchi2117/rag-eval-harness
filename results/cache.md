# Semantic cache evaluation

Replayed 30 queries per run with the no-key mock and real MiniLM embeddings. The stream is ordered as 10 initial questions, 10 paraphrases, and 10 exact repeats. Initial questions include unrelated topics and near-misses with different answers.

Each threshold starts with an empty cache and reuses the same FAISS snapshot. The embedding model was warmed before timing. Latency is wall-clock time around each in-process `/ask` request, including cache reads and writes. Retrieval uses the API defaults of five chunks and reranking off.

Hit rate uses all requests. False-hit rate uses cache hits and compares the matched question’s labeled answer intent with the requested intent. The labels measure cache substitution independently of answer quality.

| Cache threshold | Hits / requests | False hits / hits | Mean latency (ms) | Generation calls | Calls saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 0/30 (0.0%) | 0/0 (no hits) | 17.85 | 30 | 0 |
| 0.85 | 17/30 (56.7%) | 1/17 (5.9%) | 19.36 | 13 | 17 |
| 0.90 | 12/30 (40.0%) | 1/12 (8.3%) | 23.58 | 18 | 12 |
| 0.93 | 11/30 (36.7%) | 0/11 (0.0%) | 19.21 | 19 | 11 |
| 0.95 | 11/30 (36.7%) | 0/11 (0.0%) | 20.04 | 19 | 11 |
| 0.97 | 10/30 (33.3%) | 0/10 (0.0%) | 19.82 | 20 | 10 |

Calls saved is the measured difference in answer-generation invocations versus the uncached run. With a live provider, each avoided invocation for this corpus corresponds to one avoided LLM request.
This run made zero live LLM calls. Latency reflects local retrieval, mock generation, and file I/O.
All five cached runs had higher mean latency than the uncached run on this workload.

## False hits

| Threshold | Request | Expected intent | Cached question | Cached intent | Cosine similarity |
| ---: | --- | --- | --- | --- | ---: |
| 0.85 | q08 | tool-loan | q07 | book-loan | 0.8766 |
| 0.90 | q18 | tool-loan | q17 | book-loan | 0.9180 |

## Query sequence

| ID | Expected answer intent | Question |
| --- | --- | --- |
| q01 | annual-leave | How many days of annual leave do employees get per calendar year? |
| q02 | volunteer-leave | How many days of volunteer leave do employees get per calendar year? |
| q03 | lantern-runtime | How long does the Beacon L4 battery last on low brightness? |
| q04 | lantern-charge | How long does the Beacon L4 battery take to charge? |
| q05 | unused-return | What is the deadline to request a return for an unused Beacon store purchase? |
| q06 | delivery-damage | What is the deadline to report damage for a Beacon store purchase? |
| q07 | book-loan | How many days can I borrow a book from Willow Branch Library before it is due? |
| q08 | tool-loan | How many days can I borrow a tool from Willow Branch Library before it is due? |
| q09 | hotel-cap | What is the hotel reimbursement cap per night before taxes? |
| q10 | garden-compost | Which bin takes fruit and vegetable scraps in the community garden? |
| q11 | annual-leave | How many days of annual vacation do employees receive each year? |
| q12 | volunteer-leave | How many paid days off can employees use to volunteer each calendar year? |
| q13 | lantern-runtime | How many hours will a charged Beacon L4 last on its dimmest setting? |
| q14 | lantern-charge | How long does it take to charge an empty Beacon L4 battery? |
| q15 | unused-return | How long after delivery can I return an unused purchase to the Beacon store? |
| q16 | delivery-damage | How long do I have to report a damaged Beacon store delivery? |
| q17 | book-loan | How many days is a book loan at Willow Branch Library? |
| q18 | tool-loan | How many days is a tool loan at Willow Branch Library? |
| q19 | hotel-cap | What is the nightly hotel reimbursement limit, excluding taxes? |
| q20 | garden-compost | Where should I put vegetable and fruit scraps at the community garden? |
| q21 | annual-leave | How many days of annual leave do employees get per calendar year? |
| q22 | volunteer-leave | How many days of volunteer leave do employees get per calendar year? |
| q23 | lantern-runtime | How long does the Beacon L4 battery last on low brightness? |
| q24 | lantern-charge | How long does the Beacon L4 battery take to charge? |
| q25 | unused-return | What is the deadline to request a return for an unused Beacon store purchase? |
| q26 | delivery-damage | What is the deadline to report damage for a Beacon store purchase? |
| q27 | book-loan | How many days can I borrow a book from Willow Branch Library before it is due? |
| q28 | tool-loan | How many days can I borrow a tool from Willow Branch Library before it is due? |
| q29 | hotel-cap | What is the hotel reimbursement cap per night before taxes? |
| q30 | garden-compost | Which bin takes fruit and vegetable scraps in the community garden? |
