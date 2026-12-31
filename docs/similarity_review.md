# Image similarity review

SqueezeNet 1.1 ImageNet features produced 60,136 candidate pairs at threshold 0.9363216758. The pair image_001 / image_002 scored 0.944891 and looks close. Only 4 of the 112 images without reliable timestamps occur in the output.

## Visual review

Thirty pairs were viewed in contact sheets. The sample includes two close-ups and pairs spread across the score range. This is a diagnostic sample, not a random estimate of precision. The time differences below use the available timestamps. A short gap alone does not establish that the scene shows the same moment.

| Pair | Score | Time difference | Visual observation |
| --- | ---: | ---: | --- |
| image_001 / image_002 | 0.9449 | Unknown | Similar close-up; visible changes in the hands or drinks |
| image_083 / image_084 | 0.9507 | Unknown | Similar close-up; visible changes in the hands or drinks |
| image_071 / image_647 | 0.9452 | 16 s | Similar scene; nearby frames |
| image_243 / image_622 | 0.9371 | 1617 s | Similar fixed background; different moments |
| image_316 / image_365 | 0.9385 | 28 s | Similar scene; nearby frames |
| image_263 / image_508 | 0.9398 | 638 s | Similar fixed background; different moments |
| image_358 / image_627 | 0.9408 | 1077 s | Similar fixed background; different moments |
| image_367 / image_469 | 0.9419 | 153 s | Similar fixed background; different moments |
| image_248 / image_481 | 0.9431 | 705 s | Similar fixed background; different moments |
| image_410 / image_680 | 0.9448 | 72 s | Similar fixed background; different moments |
| image_244 / image_406 | 0.9450 | 569 s | Similar fixed background; different moments |
| image_488 / image_552 | 0.9460 | 124 s | Similar fixed background; different moments |
| image_400 / image_491 | 0.9472 | 150 s | Similar fixed background; different moments |
| image_337 / image_464 | 0.9484 | 164 s | Similar fixed background; different moments |
| image_312 / image_603 | 0.9494 | 1075 s | Similar fixed background; different moments |
| image_325 / image_622 | 0.9509 | 1094 s | Similar fixed background; different moments |
| image_386 / image_416 | 0.9510 | 46 s | Similar fixed background; different moments |
| image_375 / image_671 | 0.9522 | 552 s | Similar fixed background; different moments |
| image_437 / image_677 | 0.9536 | 118 s | Similar fixed background; different moments |
| image_341 / image_533 | 0.9543 | 283 s | Similar fixed background; different moments |
| image_335 / image_338 | 0.9557 | 8 s | Similar scene; nearby frames |
| image_223 / image_588 | 0.9564 | 924 s | Similar fixed background; different moments |
| image_460 / image_571 | 0.9570 | 223 s | Similar fixed background; different moments |
| image_220 / image_697 | 0.9584 | 726 s | Similar fixed background; different moments |
| image_453 / image_699 | 0.9603 | 70 s | Similar fixed background; different moments |
| image_371 / image_546 | 0.9615 | 278 s | Similar fixed background; different moments |
| image_223 / image_583 | 0.9629 | 917 s | Similar fixed background; different moments |
| image_483 / image_490 | 0.9642 | 9 s | Similar scene; nearby frames |
| image_231 / image_542 | 0.9666 | 833 s | Similar fixed background; different moments |
| image_383 / image_400 | 0.9712 | 10 s | Similar scene; nearby frames |

## Decision

23 pairs have a timestamp gap of at least 30 seconds, 5 have a smaller gap, and 2 lack timestamps. The visual review shows that a high global CNN score can reflect the unchanged background. The candidate list needs further work before it can reliably group moments. Local feature matching is promising for close-ups and should be evaluated on labelled pairs. For two reliable timestamps, the split issue gives time priority over visual similarity.
