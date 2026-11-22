// Review evidence only; not imported by the page. Generated from the P9 replay.
export const evidence = {
  "created_utc": "2026-11-13T16:45:25.878417+00:00",
  "model": "HuggingFaceTB/SmolLM2-135M",
  "summary": "6 real MLX/MPS runs; 36 optimizer updates; 150 requested terrain forwards; P9 outputs removed",
  "runs": [
    {
      "framework": "mlx",
      "method": "sft",
      "policy": "drop",
      "steps": [
        1,
        2,
        3,
        4,
        5,
        6
      ],
      "sample": {
        "step": 1,
        "row": "batch row 0; training target mask",
        "tokens": [
          {
            "id": 1,
            "text": "<|im_start|>",
            "loss": null
          },
          {
            "id": 4093,
            "text": "user",
            "loss": 17.1280460357666
          },
          {
            "id": 198,
            "text": "\n",
            "loss": 3.951690673828125
          },
          {
            "id": 9825,
            "text": "Count",
            "loss": 9.560091018676758
          },
          {
            "id": 216,
            "text": " ",
            "loss": 6.914288520812988
          },
          {
            "id": 33,
            "text": "1",
            "loss": 1.2521787881851196
          },
          {
            "id": 32,
            "text": "0",
            "loss": 2.164236307144165
          },
          {
            "id": 30,
            "text": ".",
            "loss": 3.273880958557129
          },
          {
            "id": 2,
            "text": "<|im_end|>",
            "loss": 25.388824462890625
          },
          {
            "id": 198,
            "text": "\n",
            "loss": 1.2432078123092651
          },
          {
            "id": 1,
            "text": "<|im_start|>",
            "loss": 25.665485382080078
          },
          {
            "id": 520,
            "text": "ass",
            "loss": 9.663212776184082
          },
          {
            "id": 9531,
            "text": "istant",
            "loss": 1.0458799600601196
          },
          {
            "id": 198,
            "text": "\n",
            "loss": 0.43015050888061523
          },
          {
            "id": 504,
            "text": "The",
            "loss": 6.032004356384277
          },
          {
            "id": 985,
            "text": " count",
            "loss": 4.988491058349609
          },
          {
            "id": 314,
            "text": " is",
            "loss": 2.094261646270752
          },
          {
            "id": 216,
            "text": " ",
            "loss": 3.420039653778076
          },
          {
            "id": 33,
            "text": "1",
            "loss": 0.4569469392299652
          },
          {
            "id": 32,
            "text": "0",
            "loss": 0.6435137987136841
          },
          {
            "id": 30,
            "text": ".",
            "loss": 1.9055657386779785
          },
          {
            "id": 2,
            "text": "<|im_end|>",
            "loss": 10.065193176269531
          },
          {
            "id": 198,
            "text": "\n",
            "loss": 2.631089448928833
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": 8.42458724975586
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          }
        ],
        "total_tokens": 33,
        "shown_tokens": 33,
        "truncated": false,
        "batch_key": "ad09e4f20a87083d",
        "basis": "next-token negative log likelihood (nats); unscored context is untinted; diagnostic at logged weights on the current consumed batch"
      },
      "flow": {
        "step": 6,
        "cells": [
          {
            "block": 28,
            "module": "self_attn.q_proj",
            "norm": 0.046321985987420045
          },
          {
            "block": 28,
            "module": "self_attn.v_proj",
            "norm": 0.04228177807591681
          },
          {
            "block": 29,
            "module": "self_attn.q_proj",
            "norm": 0.026461780621738575
          },
          {
            "block": 29,
            "module": "self_attn.v_proj",
            "norm": 0.06439114633931739
          }
        ],
        "blocks": [
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7,
          8,
          9,
          10,
          11,
          12,
          13,
          14,
          15,
          16,
          17,
          18,
          19,
          20,
          21,
          22,
          23,
          24,
          25,
          26,
          27,
          28,
          29
        ],
        "basis": "gradient supplied to optimizer (after accumulation)"
      },
      "optimizer": {
        "step": 6,
        "weight_norm": 2.328231501863492,
        "update_norm": 2.267697415604732e-06,
        "gradient_norm": 0.09370123071554383,
        "update_to_weight": 9.73999971132463e-07,
        "effective_lr": 2.4201362119660505e-05,
        "descent_alignment": 0.9687644485235279,
        "scheduled_lr": 3.33333300659433e-05,
        "basis": "actual parameter delta; gradient supplied to optimizer; includes decay and wrappers"
      },
      "terrain": {
        "request": "mlx-sft-drop",
        "step": 1,
        "x": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "y": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "loss": [
          [
            6.449689865112305,
            6.449689865112305,
            6.449689865112305,
            6.449689865112305,
            6.449689865112305
          ],
          [
            6.449689865112305,
            6.449689865112305,
            6.449689865112305,
            6.449689865112305,
            6.449689865112305
          ],
          [
            6.449689865112305,
            6.449689865112305,
            6.449689865112305,
            6.449689865112305,
            6.449689865112305
          ],
          [
            6.449689865112305,
            6.449689865112305,
            6.449689865112305,
            6.449689865112305,
            6.449689865112305
          ],
          [
            6.449689865112305,
            6.449689865112305,
            6.449689865112305,
            6.449689865112305,
            6.449689865112305
          ]
        ],
        "batch_key": "ad09e4f20a87083d",
        "forwards": 25,
        "seed": 17,
        "basis": "fixed diagnostic row NLL; trainable tensors; row-normalised Gaussian directions",
        "source": "https://arxiv.org/abs/1712.09913",
        "zero_filters": "unchanged",
        "biases": "unchanged",
        "seconds": 0.3367327089654282
      },
      "run_budget": {
        "parts": [
          {
            "key": "weights",
            "label": "Weights as loaded",
            "gb": 0.2505537271499634
          },
          {
            "key": "adapter",
            "label": "Trainable parameters",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "gradients",
            "label": "Gradients",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "optimizer",
            "label": "Optimizer state",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "activations",
            "label": "Activations and backward graph",
            "gb": 0.013916015625
          },
          {
            "key": "method",
            "label": "Method overhead",
            "gb": 0.0
          },
          {
            "key": "validation",
            "label": "Validation excess",
            "gb": 0.0
          },
          {
            "key": "cache",
            "label": "Retained allocator cache",
            "gb": 0.0
          },
          {
            "key": "recovery",
            "label": "Committed recovery state",
            "gb": 0.00011444091796875
          },
          {
            "key": "runtime",
            "label": "Runtime and workspaces",
            "gb": 0.26044916827231646
          }
        ],
        "basis": "run-spec estimate",
        "peak_gb": 0.5252050133422017
      },
      "memory": [
        {
          "step": null,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270249672,
            "peak_bytes": 303352178,
            "cache_bytes": 40417716,
            "rss_bytes": 767918080,
            "swap_delta_bytes": 0,
            "wired_bytes": 3173777408,
            "available_bytes": 6636396544,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4887330824
          }
        },
        {
          "step": 1,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270228386,
            "peak_bytes": 319193302,
            "cache_bytes": 52436123,
            "rss_bytes": 770834432,
            "swap_delta_bytes": 0,
            "wired_bytes": 3188539392,
            "available_bytes": 6619070464,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4887330824
          }
        },
        {
          "step": 2,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270290044,
            "peak_bytes": 319229360,
            "cache_bytes": 51218487,
            "rss_bytes": 772964352,
            "swap_delta_bytes": 0,
            "wired_bytes": 3186950144,
            "available_bytes": 6621216768,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4887330824
          }
        },
        {
          "step": 3,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270265468,
            "peak_bytes": 319245748,
            "cache_bytes": 51471125,
            "rss_bytes": 773472256,
            "swap_delta_bytes": 0,
            "wired_bytes": 3187113984,
            "available_bytes": 6618005504,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4887330824
          }
        },
        {
          "step": 4,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270265468,
            "peak_bytes": 319245748,
            "cache_bytes": 51462933,
            "rss_bytes": 773062656,
            "swap_delta_bytes": 0,
            "wired_bytes": 3187130368,
            "available_bytes": 6623215616,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4887330824
          }
        },
        {
          "step": 5,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270265468,
            "peak_bytes": 319245748,
            "cache_bytes": 50306837,
            "rss_bytes": 773062656,
            "swap_delta_bytes": 0,
            "wired_bytes": 3185721344,
            "available_bytes": 6609870848,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4887330824
          }
        },
        {
          "step": 6,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270268540,
            "peak_bytes": 319307184,
            "cache_bytes": 52571093,
            "rss_bytes": 772964352,
            "swap_delta_bytes": 0,
            "wired_bytes": 3119235072,
            "available_bytes": 6661472256,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4887330824
          }
        }
      ],
      "final_kind": "done",
      "events_sha256": "04fbe3c5fb7fca00a9f7913a0b565ce680bdd888d61ee7c0d10f6bfa9279e914"
    },
    {
      "framework": "torch",
      "method": "sft",
      "policy": "drop",
      "steps": [
        1,
        2,
        3,
        4,
        5,
        6
      ],
      "sample": {
        "step": 1,
        "row": "batch row 0",
        "tokens": [
          {
            "id": 1,
            "text": "<|im_start|>",
            "loss": null
          },
          {
            "id": 4093,
            "text": "user",
            "loss": 17.204639434814453
          },
          {
            "id": 198,
            "text": "\n",
            "loss": 3.9430184364318848
          },
          {
            "id": 9825,
            "text": "Count",
            "loss": 9.620166778564453
          },
          {
            "id": 216,
            "text": " ",
            "loss": 6.740920066833496
          },
          {
            "id": 34,
            "text": "2",
            "loss": 1.9662747383117676
          },
          {
            "id": 30,
            "text": ".",
            "loss": 3.254101276397705
          },
          {
            "id": 2,
            "text": "<|im_end|>",
            "loss": 25.416223526000977
          },
          {
            "id": 198,
            "text": "\n",
            "loss": 1.271505355834961
          },
          {
            "id": 1,
            "text": "<|im_start|>",
            "loss": 25.380046844482422
          },
          {
            "id": 520,
            "text": "ass",
            "loss": 9.776031494140625
          },
          {
            "id": 9531,
            "text": "istant",
            "loss": 1.0527955293655396
          },
          {
            "id": 198,
            "text": "\n",
            "loss": 0.44022801518440247
          },
          {
            "id": 504,
            "text": "The",
            "loss": 5.823671817779541
          },
          {
            "id": 985,
            "text": " count",
            "loss": 5.329034328460693
          },
          {
            "id": 314,
            "text": " is",
            "loss": 2.1975250244140625
          },
          {
            "id": 216,
            "text": " ",
            "loss": 3.6593832969665527
          },
          {
            "id": 34,
            "text": "2",
            "loss": 1.2392852306365967
          },
          {
            "id": 30,
            "text": ".",
            "loss": 2.88061261177063
          },
          {
            "id": 2,
            "text": "<|im_end|>",
            "loss": 9.70931625366211
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": 8.285640716552734
          }
        ],
        "total_tokens": 21,
        "shown_tokens": 21,
        "truncated": false,
        "batch_key": "018ec0589b89123b",
        "basis": "next-token negative log likelihood (nats); unscored context is untinted; diagnostic at logged weights on the current consumed batch",
        "mask_basis": "training labels"
      },
      "flow": {
        "step": 6,
        "cells": [
          {
            "block": 28,
            "module": "self_attn.q_proj",
            "norm": 0.04695335117650126
          },
          {
            "block": 28,
            "module": "self_attn.v_proj",
            "norm": 0.05587673512565528
          },
          {
            "block": 29,
            "module": "self_attn.q_proj",
            "norm": 0.02482750621155331
          },
          {
            "block": 29,
            "module": "self_attn.v_proj",
            "norm": 0.04955909124199414
          }
        ],
        "blocks": [
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7,
          8,
          9,
          10,
          11,
          12,
          13,
          14,
          15,
          16,
          17,
          18,
          19,
          20,
          21,
          22,
          23,
          24,
          25,
          26,
          27,
          28,
          29
        ],
        "basis": "gradient supplied to optimizer (after clipping)"
      },
      "optimizer": {
        "step": 6,
        "weight_norm": 2.3147827431957038,
        "update_norm": 2.233019549595035e-06,
        "gradient_norm": 0.09164788761571926,
        "update_to_weight": 9.646778109777206e-07,
        "effective_lr": 2.436520478200342e-05,
        "descent_alignment": 0.9680878417078937,
        "scheduled_lr": null,
        "basis": "actual parameter delta; gradient supplied to optimizer; includes decay and wrappers",
        "groups": [
          {
            "lr": 1.6666666666666664e-05,
            "parameters": 15360
          }
        ]
      },
      "terrain": {
        "request": "torch-sft-drop",
        "step": 1,
        "x": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "y": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "loss": [
          [
            7.259522438049316,
            7.259521484375,
            7.259521484375,
            7.259521484375,
            7.259521484375
          ],
          [
            7.259521484375,
            7.259521484375,
            7.259522914886475,
            7.259521484375,
            7.259521484375
          ],
          [
            7.259521484375,
            7.259522438049316,
            7.259520530700684,
            7.259522438049316,
            7.259521484375
          ],
          [
            7.259521484375,
            7.259521484375,
            7.259521484375,
            7.259522438049316,
            7.259521484375
          ],
          [
            7.259522438049316,
            7.259521484375,
            7.259522438049316,
            7.259520053863525,
            7.259521484375
          ]
        ],
        "batch_key": "018ec0589b89123b",
        "forwards": 25,
        "seed": 17,
        "basis": "fixed diagnostic row NLL; trainable tensors; row-normalised Gaussian directions",
        "source": "https://arxiv.org/abs/1712.09913",
        "zero_filters": "unchanged",
        "biases": "unchanged",
        "seconds": 1.8117438749759458
      },
      "run_budget": {
        "parts": [
          {
            "key": "weights",
            "label": "Weights as loaded",
            "gb": 0.5011074542999268
          },
          {
            "key": "adapter",
            "label": "Trainable parameters",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "gradients",
            "label": "Gradients",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "optimizer",
            "label": "Optimizer state",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "activations",
            "label": "Activations and backward graph",
            "gb": 0.01611328125
          },
          {
            "key": "method",
            "label": "Method overhead",
            "gb": 0.0
          },
          {
            "key": "validation",
            "label": "Validation excess",
            "gb": 0.0
          },
          {
            "key": "cache",
            "label": "Retained allocator cache",
            "gb": 0.0
          },
          {
            "key": "recovery",
            "label": "Committed recovery state",
            "gb": 0.0
          },
          {
            "key": "runtime",
            "label": "Runtime and workspaces",
            "gb": 0.542831063270569
          }
        ],
        "basis": "run-spec estimate",
        "peak_gb": 1.0602234601974487
      },
      "memory": [
        {
          "step": null,
          "memory": {
            "backend": "mps",
            "active_bytes": 539289344,
            "peak_bytes": 557451520,
            "cache_bytes": 571889920,
            "rss_bytes": 524468224,
            "swap_delta_bytes": 0,
            "wired_bytes": 4611194880,
            "available_bytes": 4337090560,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3175569152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 1,
          "memory": {
            "backend": "mps",
            "active_bytes": 539169792,
            "peak_bytes": 557451520,
            "cache_bytes": 590883840,
            "rss_bytes": 670580736,
            "swap_delta_bytes": 0,
            "wired_bytes": 4329390080,
            "available_bytes": 4564262912,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3175569152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 2,
          "memory": {
            "backend": "mps",
            "active_bytes": 539169792,
            "peak_bytes": 557451520,
            "cache_bytes": 590883840,
            "rss_bytes": 664272896,
            "swap_delta_bytes": 0,
            "wired_bytes": 4350328832,
            "available_bytes": 4459364352,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3175569152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 3,
          "memory": {
            "backend": "mps",
            "active_bytes": 539169792,
            "peak_bytes": 557451520,
            "cache_bytes": 590883840,
            "rss_bytes": 659603456,
            "swap_delta_bytes": 0,
            "wired_bytes": 4312858624,
            "available_bytes": 4398800896,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3175569152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 4,
          "memory": {
            "backend": "mps",
            "active_bytes": 539169792,
            "peak_bytes": 557451520,
            "cache_bytes": 590883840,
            "rss_bytes": 659832832,
            "swap_delta_bytes": 0,
            "wired_bytes": 4245340160,
            "available_bytes": 4414464000,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3175569152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 5,
          "memory": {
            "backend": "mps",
            "active_bytes": 539169792,
            "peak_bytes": 557451520,
            "cache_bytes": 590883840,
            "rss_bytes": 660078592,
            "swap_delta_bytes": 0,
            "wired_bytes": 4174381056,
            "available_bytes": 4470505472,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3175569152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 6,
          "memory": {
            "backend": "mps",
            "active_bytes": 539169792,
            "peak_bytes": 557451520,
            "cache_bytes": 590883840,
            "rss_bytes": 660258816,
            "swap_delta_bytes": 0,
            "wired_bytes": 4180803584,
            "available_bytes": 4477632512,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3175569152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        }
      ],
      "final_kind": "done",
      "events_sha256": "9acbd74d441c56111a5cac02f48530c09df73f6bd3bd5d315f4ec74c9872d3af"
    },
    {
      "framework": "mlx",
      "method": "dpo",
      "policy": "keep_end",
      "steps": [
        1,
        2,
        3,
        4,
        5,
        6
      ],
      "sample": {
        "step": 1,
        "row": "chosen row 0; training target mask",
        "tokens": [
          {
            "id": 1,
            "text": "<|im_start|>",
            "loss": null
          },
          {
            "id": 4093,
            "text": "user",
            "loss": null
          },
          {
            "id": 198,
            "text": "\n",
            "loss": null
          },
          {
            "id": 9825,
            "text": "Count",
            "loss": null
          },
          {
            "id": 216,
            "text": " ",
            "loss": null
          },
          {
            "id": 33,
            "text": "1",
            "loss": null
          },
          {
            "id": 33,
            "text": "1",
            "loss": null
          },
          {
            "id": 30,
            "text": ".",
            "loss": null
          },
          {
            "id": 2,
            "text": "<|im_end|>",
            "loss": null
          },
          {
            "id": 198,
            "text": "\n",
            "loss": null
          },
          {
            "id": 1,
            "text": "<|im_start|>",
            "loss": null
          },
          {
            "id": 520,
            "text": "ass",
            "loss": null
          },
          {
            "id": 9531,
            "text": "istant",
            "loss": null
          },
          {
            "id": 198,
            "text": "\n",
            "loss": null
          },
          {
            "id": 504,
            "text": "The",
            "loss": 5.8750224113464355
          },
          {
            "id": 985,
            "text": " count",
            "loss": 5.068728446960449
          },
          {
            "id": 314,
            "text": " is",
            "loss": 2.153310537338257
          },
          {
            "id": 216,
            "text": " ",
            "loss": 3.232776165008545
          },
          {
            "id": 33,
            "text": "1",
            "loss": 0.5082973837852478
          },
          {
            "id": 33,
            "text": "1",
            "loss": 0.991889476776123
          },
          {
            "id": 30,
            "text": ".",
            "loss": 1.8126899003982544
          },
          {
            "id": 2,
            "text": "<|im_end|>",
            "loss": 10.67127799987793
          },
          {
            "id": 198,
            "text": "\n",
            "loss": 2.642098903656006
          }
        ],
        "total_tokens": 23,
        "shown_tokens": 23,
        "truncated": false,
        "batch_key": "4005ee0ad2f38f43",
        "basis": "next-token negative log likelihood (nats); unscored context is untinted; diagnostic at logged weights on the current consumed batch"
      },
      "flow": {
        "step": 6,
        "cells": [
          {
            "block": 28,
            "module": "self_attn.q_proj",
            "norm": 0.09008115084824247
          },
          {
            "block": 28,
            "module": "self_attn.v_proj",
            "norm": 0.02328580499014547
          },
          {
            "block": 29,
            "module": "self_attn.q_proj",
            "norm": 0.033015840331147496
          },
          {
            "block": 29,
            "module": "self_attn.v_proj",
            "norm": 0.017401324350938115
          }
        ],
        "blocks": [
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7,
          8,
          9,
          10,
          11,
          12,
          13,
          14,
          15,
          16,
          17,
          18,
          19,
          20,
          21,
          22,
          23,
          24,
          25,
          26,
          27,
          28,
          29
        ],
        "basis": "gradient supplied to optimizer (after accumulation)"
      },
      "optimizer": {
        "step": 6,
        "weight_norm": 2.3282949910412163,
        "update_norm": 0.010249856237018077,
        "gradient_norm": 0.10024816780901318,
        "update_to_weight": 0.004402301373518967,
        "effective_lr": 0.10224482363154498,
        "descent_alignment": 0.30689412669718885,
        "scheduled_lr": 3.33333300659433e-05,
        "basis": "actual parameter delta; gradient supplied to optimizer; includes decay and wrappers"
      },
      "terrain": {
        "request": "mlx-dpo-keep_end",
        "step": 1,
        "x": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "y": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "loss": [
          [
            3.649275541305542,
            3.665482759475708,
            3.6377742290496826,
            3.6625442504882812,
            3.6588528156280518
          ],
          [
            3.66021466255188,
            3.672668933868408,
            3.651306629180908,
            3.6556053161621094,
            3.6732940673828125
          ],
          [
            3.674870014190674,
            3.6669323444366455,
            3.661787986755371,
            3.676435708999634,
            3.6612985134124756
          ],
          [
            3.654210329055786,
            3.6683218479156494,
            3.6780734062194824,
            3.6737496852874756,
            3.6801998615264893
          ],
          [
            3.667586088180542,
            3.6704821586608887,
            3.6672232151031494,
            3.655247211456299,
            3.67110276222229
          ]
        ],
        "batch_key": "4005ee0ad2f38f43",
        "forwards": 25,
        "seed": 17,
        "basis": "fixed diagnostic row NLL; trainable tensors; row-normalised Gaussian directions",
        "source": "https://arxiv.org/abs/1712.09913",
        "zero_filters": "unchanged",
        "biases": "unchanged",
        "seconds": 0.7062210830044933
      },
      "run_budget": {
        "parts": [
          {
            "key": "weights",
            "label": "Weights as loaded",
            "gb": 0.2505537271499634
          },
          {
            "key": "adapter",
            "label": "Trainable parameters",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "gradients",
            "label": "Gradients",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "optimizer",
            "label": "Optimizer state",
            "gb": 0.00011444091796875
          },
          {
            "key": "activations",
            "label": "Activations and backward graph",
            "gb": 0.013916015625
          },
          {
            "key": "method",
            "label": "Method overhead",
            "gb": 0.2644697427749634
          },
          {
            "key": "validation",
            "label": "Validation excess",
            "gb": 0.0
          },
          {
            "key": "cache",
            "label": "Retained allocator cache",
            "gb": 0.0
          },
          {
            "key": "recovery",
            "label": "Committed recovery state",
            "gb": 0.000171661376953125
          },
          {
            "key": "runtime",
            "label": "Runtime and workspaces",
            "gb": 0.26044916827231646
          }
        ],
        "basis": "run-spec estimate",
        "peak_gb": 0.7897891970351338
      },
      "memory": [
        {
          "step": null,
          "memory": {
            "backend": "mlx",
            "active_bytes": 540271944,
            "peak_bytes": 631043182,
            "cache_bytes": 129693192,
            "rss_bytes": 1013628928,
            "swap_delta_bytes": 0,
            "wired_bytes": 3713368064,
            "available_bytes": 5569134592,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4191436808
          }
        },
        {
          "step": 1,
          "memory": {
            "backend": "mlx",
            "active_bytes": 540272502,
            "peak_bytes": 637051672,
            "cache_bytes": 66402294,
            "rss_bytes": 996868096,
            "swap_delta_bytes": 0,
            "wired_bytes": 3640213504,
            "available_bytes": 5716819968,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4191436808
          }
        },
        {
          "step": 2,
          "memory": {
            "backend": "mlx",
            "active_bytes": 540395534,
            "peak_bytes": 637051672,
            "cache_bytes": 69046742,
            "rss_bytes": 1004535808,
            "swap_delta_bytes": 0,
            "wired_bytes": 3547152384,
            "available_bytes": 5658763264,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4191436808
          }
        },
        {
          "step": 3,
          "memory": {
            "backend": "mlx",
            "active_bytes": 540395534,
            "peak_bytes": 637051672,
            "cache_bytes": 67977001,
            "rss_bytes": 1004765184,
            "swap_delta_bytes": 0,
            "wired_bytes": 3621027840,
            "available_bytes": 5608685568,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4191436808
          }
        },
        {
          "step": 4,
          "memory": {
            "backend": "mlx",
            "active_bytes": 540395534,
            "peak_bytes": 637051672,
            "cache_bytes": 68202069,
            "rss_bytes": 1004912640,
            "swap_delta_bytes": 0,
            "wired_bytes": 3667542016,
            "available_bytes": 5541150720,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4191436808
          }
        },
        {
          "step": 5,
          "memory": {
            "backend": "mlx",
            "active_bytes": 540395534,
            "peak_bytes": 637051672,
            "cache_bytes": 69142309,
            "rss_bytes": 1005223936,
            "swap_delta_bytes": 0,
            "wired_bytes": 3647209472,
            "available_bytes": 5561581568,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4191436808
          }
        },
        {
          "step": 6,
          "memory": {
            "backend": "mlx",
            "active_bytes": 540395534,
            "peak_bytes": 650539146,
            "cache_bytes": 134023825,
            "rss_bytes": 1005420544,
            "swap_delta_bytes": 0,
            "wired_bytes": 3698868224,
            "available_bytes": 5486034944,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4191436808
          }
        }
      ],
      "final_kind": "done",
      "events_sha256": "eb45a458c52e33ba5f1ae9a5fa4dfdb3e60c551c3807eba5ccf8a4d743fdba3b"
    },
    {
      "framework": "torch",
      "method": "dpo",
      "policy": "keep_end",
      "steps": [
        1,
        2,
        3,
        4,
        5,
        6
      ],
      "sample": {
        "step": 1,
        "row": "batch row 0",
        "tokens": [
          {
            "id": 2229,
            "text": " word",
            "loss": null
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585880279541016
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.58587646484375
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585891246795654
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585893630981445
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585872173309326
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585875034332275
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.58587646484375
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585875988006592
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585893630981445
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585879325866699
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585888862609863
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585875988006592
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585882186889648
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585872650146484
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585882663726807
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585866928100586
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585887908935547
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585874557495117
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585890769958496
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585897445678711
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585879802703857
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.5858869552612305
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585872650146484
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585888862609863
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.5858964920043945
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585887908935547
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585893630981445
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585884094238281
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585867881774902
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585895538330078
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585876941680908
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585870742797852
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585896015167236
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585884094238281
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585876941680908
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585866928100586
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585879325866699
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585875511169434
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585879325866699
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585868835449219
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585868835449219
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585883140563965
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585890769958496
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585890769958496
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585896015167236
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585886001586914
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.58587121963501
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585871696472168
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585881233215332
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585887908935547
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585905075073242
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585885047912598
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585870742797852
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.5858683586120605
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585874080657959
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.58588981628418
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585886001586914
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585872650146484
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.58587646484375
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 7.585881233215332
          },
          {
            "id": 216,
            "text": " ",
            "loss": 5.500577926635742
          },
          {
            "id": 2,
            "text": "<|im_end|>",
            "loss": 25.62561798095703
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": 7.880039215087891
          }
        ],
        "total_tokens": 64,
        "shown_tokens": 64,
        "truncated": false,
        "batch_key": "caa63ee2924c7d9f",
        "basis": "next-token negative log likelihood (nats); unscored context is untinted; diagnostic at logged weights on the current consumed batch",
        "mask_basis": "training labels"
      },
      "flow": {
        "step": 6,
        "cells": [
          {
            "block": 28,
            "module": "self_attn.q_proj",
            "norm": 0.05343668520943189
          },
          {
            "block": 28,
            "module": "self_attn.v_proj",
            "norm": 0.022454918200991117
          },
          {
            "block": 29,
            "module": "self_attn.q_proj",
            "norm": 0.01499370604486976
          },
          {
            "block": 29,
            "module": "self_attn.v_proj",
            "norm": 0.016783309982848774
          }
        ],
        "blocks": [
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7,
          8,
          9,
          10,
          11,
          12,
          13,
          14,
          15,
          16,
          17,
          18,
          19,
          20,
          21,
          22,
          23,
          24,
          25,
          26,
          27,
          28,
          29
        ],
        "basis": "gradient supplied to optimizer (after clipping)"
      },
      "optimizer": {
        "step": 6,
        "weight_norm": 2.3150798812245577,
        "update_norm": 0.0016240154794133856,
        "gradient_norm": 0.062178721380593494,
        "update_to_weight": 0.0007014943599070825,
        "effective_lr": 0.026118508765608915,
        "descent_alignment": 0.2838732019694194,
        "scheduled_lr": null,
        "basis": "actual parameter delta; gradient supplied to optimizer; includes decay and wrappers",
        "groups": [
          {
            "lr": 1.6666666666666664e-05,
            "parameters": 15360
          }
        ]
      },
      "terrain": {
        "request": "torch-dpo-keep_end",
        "step": 1,
        "x": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "y": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "loss": [
          [
            7.843796253204346,
            7.843796730041504,
            7.843796253204346,
            7.843797206878662,
            7.84379768371582
          ],
          [
            7.843796253204346,
            7.843796730041504,
            7.843797206878662,
            7.843798637390137,
            7.843796253204346
          ],
          [
            7.84379768371582,
            7.843796253204346,
            7.843795299530029,
            7.84379768371582,
            7.843797206878662
          ],
          [
            7.843796730041504,
            7.843796730041504,
            7.843796730041504,
            7.843795299530029,
            7.843796730041504
          ],
          [
            7.84379768371582,
            7.84379768371582,
            7.843796730041504,
            7.843795299530029,
            7.843796730041504
          ]
        ],
        "batch_key": "caa63ee2924c7d9f",
        "forwards": 25,
        "seed": 17,
        "basis": "fixed diagnostic row NLL; trainable tensors; row-normalised Gaussian directions",
        "source": "https://arxiv.org/abs/1712.09913",
        "zero_filters": "unchanged",
        "biases": "unchanged",
        "seconds": 0.9970060830237344
      },
      "run_budget": {
        "parts": [
          {
            "key": "weights",
            "label": "Weights as loaded",
            "gb": 0.5011074542999268
          },
          {
            "key": "adapter",
            "label": "Trainable parameters",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "gradients",
            "label": "Gradients",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "optimizer",
            "label": "Optimizer state",
            "gb": 0.00011444091796875
          },
          {
            "key": "activations",
            "label": "Activations and backward graph",
            "gb": 0.01611328125
          },
          {
            "key": "method",
            "label": "Method overhead",
            "gb": 0.01611328125
          },
          {
            "key": "validation",
            "label": "Validation excess",
            "gb": 0.0
          },
          {
            "key": "cache",
            "label": "Retained allocator cache",
            "gb": 0.0
          },
          {
            "key": "recovery",
            "label": "Committed recovery state",
            "gb": 0.0
          },
          {
            "key": "runtime",
            "label": "Runtime and workspaces",
            "gb": 0.542831063270569
          }
        ],
        "basis": "run-spec estimate",
        "peak_gb": 1.076393961906433
      },
      "memory": [
        {
          "step": null,
          "memory": {
            "backend": "mps",
            "active_bytes": 539412224,
            "peak_bytes": 584202240,
            "cache_bytes": 590641408,
            "rss_bytes": 1078624256,
            "swap_delta_bytes": 0,
            "wired_bytes": 4073603072,
            "available_bytes": 5166317568,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3673745152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 1,
          "memory": {
            "backend": "mps",
            "active_bytes": 539296256,
            "peak_bytes": 584202240,
            "cache_bytes": 601243136,
            "rss_bytes": 1081737216,
            "swap_delta_bytes": 0,
            "wired_bytes": 4125589504,
            "available_bytes": 5088600064,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3673745152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 2,
          "memory": {
            "backend": "mps",
            "active_bytes": 539293952,
            "peak_bytes": 584202240,
            "cache_bytes": 602294016,
            "rss_bytes": 1083490304,
            "swap_delta_bytes": 0,
            "wired_bytes": 4073701376,
            "available_bytes": 5110554624,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3673745152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 3,
          "memory": {
            "backend": "mps",
            "active_bytes": 539293952,
            "peak_bytes": 584202240,
            "cache_bytes": 602294016,
            "rss_bytes": 1083506688,
            "swap_delta_bytes": 0,
            "wired_bytes": 4084727808,
            "available_bytes": 5055438848,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3673745152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 4,
          "memory": {
            "backend": "mps",
            "active_bytes": 539293952,
            "peak_bytes": 584202240,
            "cache_bytes": 602294016,
            "rss_bytes": 795672576,
            "swap_delta_bytes": 0,
            "wired_bytes": 4185784320,
            "available_bytes": 4907614208,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3673745152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 5,
          "memory": {
            "backend": "mps",
            "active_bytes": 539293952,
            "peak_bytes": 584202240,
            "cache_bytes": 600196864,
            "rss_bytes": 577896448,
            "swap_delta_bytes": 0,
            "wired_bytes": 4489510912,
            "available_bytes": 4350787584,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3673745152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 6,
          "memory": {
            "backend": "mps",
            "active_bytes": 539293952,
            "peak_bytes": 584202240,
            "cache_bytes": 600196864,
            "rss_bytes": 424755200,
            "swap_delta_bytes": 0,
            "wired_bytes": 4711907328,
            "available_bytes": 4196057088,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3673745152,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        }
      ],
      "final_kind": "done",
      "events_sha256": "71f858bc6634732002b3f33c674b5805845b056eb6b917960842c9978fa2e9e3"
    },
    {
      "framework": "mlx",
      "method": "orpo",
      "policy": "keep_start",
      "steps": [
        1,
        2,
        3,
        4,
        5,
        6
      ],
      "sample": {
        "step": 1,
        "row": "chosen row 0; training target mask",
        "tokens": [
          {
            "id": 1,
            "text": "<|im_start|>",
            "loss": null
          },
          {
            "id": 4093,
            "text": "user",
            "loss": null
          },
          {
            "id": 198,
            "text": "\n",
            "loss": null
          },
          {
            "id": 9825,
            "text": "Count",
            "loss": null
          },
          {
            "id": 216,
            "text": " ",
            "loss": null
          },
          {
            "id": 33,
            "text": "1",
            "loss": null
          },
          {
            "id": 33,
            "text": "1",
            "loss": null
          },
          {
            "id": 30,
            "text": ".",
            "loss": null
          },
          {
            "id": 2,
            "text": "<|im_end|>",
            "loss": null
          },
          {
            "id": 198,
            "text": "\n",
            "loss": null
          },
          {
            "id": 1,
            "text": "<|im_start|>",
            "loss": null
          },
          {
            "id": 520,
            "text": "ass",
            "loss": null
          },
          {
            "id": 9531,
            "text": "istant",
            "loss": null
          },
          {
            "id": 198,
            "text": "\n",
            "loss": null
          },
          {
            "id": 504,
            "text": "The",
            "loss": 5.862452507019043
          },
          {
            "id": 985,
            "text": " count",
            "loss": 5.061771869659424
          },
          {
            "id": 314,
            "text": " is",
            "loss": 2.1526811122894287
          },
          {
            "id": 216,
            "text": " ",
            "loss": 3.257131814956665
          },
          {
            "id": 33,
            "text": "1",
            "loss": 0.5085500478744507
          },
          {
            "id": 33,
            "text": "1",
            "loss": 0.9919158220291138
          },
          {
            "id": 30,
            "text": ".",
            "loss": 1.9201724529266357
          },
          {
            "id": 2,
            "text": "<|im_end|>",
            "loss": 10.57215690612793
          },
          {
            "id": 198,
            "text": "\n",
            "loss": 2.6487677097320557
          },
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          }
        ],
        "total_tokens": 24,
        "shown_tokens": 24,
        "truncated": false,
        "batch_key": "65cf26422f898b0d",
        "basis": "next-token negative log likelihood (nats); unscored context is untinted; diagnostic at logged weights on the current consumed batch"
      },
      "flow": {
        "step": 6,
        "cells": [
          {
            "block": 28,
            "module": "self_attn.q_proj",
            "norm": 0.11997315156275665
          },
          {
            "block": 28,
            "module": "self_attn.v_proj",
            "norm": 0.054270174859514644
          },
          {
            "block": 29,
            "module": "self_attn.q_proj",
            "norm": 0.06086594347449997
          },
          {
            "block": 29,
            "module": "self_attn.v_proj",
            "norm": 0.05599048626133768
          }
        ],
        "blocks": [
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7,
          8,
          9,
          10,
          11,
          12,
          13,
          14,
          15,
          16,
          17,
          18,
          19,
          20,
          21,
          22,
          23,
          24,
          25,
          26,
          27,
          28,
          29
        ],
        "basis": "gradient supplied to optimizer (after accumulation)"
      },
      "optimizer": {
        "step": 6,
        "weight_norm": 2.3096748828401386,
        "update_norm": 0.010825554683559216,
        "gradient_norm": 0.15549407134567783,
        "update_to_weight": 0.004687046979636958,
        "effective_lr": 0.0696203693804698,
        "descent_alignment": 0.41207611738436956,
        "scheduled_lr": 3.33333300659433e-05,
        "basis": "actual parameter delta; gradient supplied to optimizer; includes decay and wrappers"
      },
      "terrain": {
        "request": "mlx-orpo-keep_start",
        "step": 1,
        "x": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "y": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "loss": [
          [
            3.639543294906616,
            3.65714693069458,
            3.6398839950561523,
            3.6525752544403076,
            3.63924241065979
          ],
          [
            3.6483449935913086,
            3.6522903442382812,
            3.643296241760254,
            3.6413912773132324,
            3.685807943344116
          ],
          [
            3.685607433319092,
            3.675764799118042,
            3.6639556884765625,
            3.6770222187042236,
            3.658986806869507
          ],
          [
            3.6637649536132812,
            3.6711955070495605,
            3.6681807041168213,
            3.6750729084014893,
            3.6797561645507812
          ],
          [
            3.6603236198425293,
            3.6706058979034424,
            3.635993003845215,
            3.662428855895996,
            3.6564221382141113
          ]
        ],
        "batch_key": "65cf26422f898b0d",
        "forwards": 25,
        "seed": 17,
        "basis": "fixed diagnostic row NLL; trainable tensors; row-normalised Gaussian directions",
        "source": "https://arxiv.org/abs/1712.09913",
        "zero_filters": "unchanged",
        "biases": "unchanged",
        "seconds": 0.26464012498036027
      },
      "run_budget": {
        "parts": [
          {
            "key": "weights",
            "label": "Weights as loaded",
            "gb": 0.2505537271499634
          },
          {
            "key": "adapter",
            "label": "Trainable parameters",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "gradients",
            "label": "Gradients",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "optimizer",
            "label": "Optimizer state",
            "gb": 0.00011444091796875
          },
          {
            "key": "activations",
            "label": "Activations and backward graph",
            "gb": 0.013916015625
          },
          {
            "key": "method",
            "label": "Method overhead",
            "gb": 0.013916015625
          },
          {
            "key": "validation",
            "label": "Validation excess",
            "gb": 0.0
          },
          {
            "key": "cache",
            "label": "Retained allocator cache",
            "gb": 0.0
          },
          {
            "key": "recovery",
            "label": "Committed recovery state",
            "gb": 0.000171661376953125
          },
          {
            "key": "runtime",
            "label": "Runtime and workspaces",
            "gb": 0.26044916827231646
          }
        ],
        "basis": "run-spec estimate",
        "peak_gb": 0.5392354698851705
      },
      "memory": [
        {
          "step": null,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270258888,
            "peak_bytes": 315638698,
            "cache_bytes": 71771146,
            "rss_bytes": 772800512,
            "swap_delta_bytes": 0,
            "wired_bytes": 3909844992,
            "available_bytes": 5560582144,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4275019784
          }
        },
        {
          "step": 1,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270274850,
            "peak_bytes": 329260564,
            "cache_bytes": 46205960,
            "rss_bytes": 775536640,
            "swap_delta_bytes": 0,
            "wired_bytes": 3912433664,
            "available_bytes": 5557624832,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4275019784
          }
        },
        {
          "step": 2,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270397943,
            "peak_bytes": 329260564,
            "cache_bytes": 45555412,
            "rss_bytes": 779730944,
            "swap_delta_bytes": 0,
            "wired_bytes": 3891118080,
            "available_bytes": 5574197248,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4275019784
          }
        },
        {
          "step": 3,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270382583,
            "peak_bytes": 329260564,
            "cache_bytes": 45665430,
            "rss_bytes": 779829248,
            "swap_delta_bytes": 0,
            "wired_bytes": 3891396608,
            "available_bytes": 5587173376,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4275019784
          }
        },
        {
          "step": 4,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270397943,
            "peak_bytes": 329260564,
            "cache_bytes": 45619154,
            "rss_bytes": 779714560,
            "swap_delta_bytes": 0,
            "wired_bytes": 3684417536,
            "available_bytes": 5921832960,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4275019784
          }
        },
        {
          "step": 5,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270382583,
            "peak_bytes": 329260564,
            "cache_bytes": 45805662,
            "rss_bytes": 780025856,
            "swap_delta_bytes": 0,
            "wired_bytes": 3674931200,
            "available_bytes": 6022578176,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4275019784
          }
        },
        {
          "step": 6,
          "memory": {
            "backend": "mlx",
            "active_bytes": 270382583,
            "peak_bytes": 329506769,
            "cache_bytes": 104789509,
            "rss_bytes": 780386304,
            "swap_delta_bytes": 0,
            "wired_bytes": 3568762880,
            "available_bytes": 6109413376,
            "reserve_bytes": 2147483648,
            "limit_bytes": 4275019784
          }
        }
      ],
      "final_kind": "done",
      "events_sha256": "5e96491149fb221e55c8546835c543a07135c75ab888dd03892a5649538ca9e6"
    },
    {
      "framework": "torch",
      "method": "orpo",
      "policy": "keep_start",
      "steps": [
        1,
        2,
        3,
        4,
        5,
        6
      ],
      "sample": {
        "step": 1,
        "row": "batch row 0",
        "tokens": [
          {
            "id": 0,
            "text": "<|endoftext|>",
            "loss": null
          },
          {
            "id": 49,
            "text": "A",
            "loss": 5.702420234680176
          },
          {
            "id": 1035,
            "text": " very",
            "loss": 6.283830642700195
          },
          {
            "id": 986,
            "text": " long",
            "loss": 3.2204716205596924
          },
          {
            "id": 4505,
            "text": " row",
            "loss": 6.471858501434326
          },
          {
            "id": 30,
            "text": ".",
            "loss": 4.318710803985596
          },
          {
            "id": 3002,
            "text": "word",
            "loss": 14.720861434936523
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 6.678642272949219
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 4.976781368255615
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 1.3651789426803589
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 1.0560126304626465
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.7204319834709167
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.5297641158103943
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.3984709084033966
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.3071673512458801
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.24078355729579926
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.1994566172361374
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.1711626648902893
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.15193630754947662
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.13943792879581451
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.12828004360198975
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.1180916503071785
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.11044872552156448
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.10437259078025818
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.09872987121343613
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.09286439418792725
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.0856160819530487
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.07742853462696075
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.06643354147672653
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.059121061116456985
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.055367860943078995
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.05524333938956261
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.05637253075838089
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.05568700656294823
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.052229005843400955
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.04819219186902046
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.045229531824588776
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.04382050037384033
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.04358839616179466
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.042297955602407455
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.040406450629234314
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.03967437148094177
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.03930973634123802
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.039055489003658295
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.0387236550450325
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.03842819482088089
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.036377277225255966
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.033297840505838394
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.03023260086774826
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.027387620881199837
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.02499237097799778
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.02314690873026848
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.021405622363090515
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.019727807492017746
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.01837587170302868
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.017618577927350998
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.017933601513504982
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.019237490370869637
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.020384110510349274
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.02046213299036026
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.019488409161567688
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.018126197159290314
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.016916152089834213
          },
          {
            "id": 2229,
            "text": " word",
            "loss": 0.01603364385664463
          }
        ],
        "total_tokens": 64,
        "shown_tokens": 64,
        "truncated": false,
        "batch_key": "db28defaac91245c",
        "basis": "next-token negative log likelihood (nats); unscored context is untinted; diagnostic at logged weights on the current consumed batch",
        "mask_basis": "attention mask; diagnostic includes prompt"
      },
      "flow": {
        "step": 6,
        "cells": [
          {
            "block": 28,
            "module": "self_attn.q_proj",
            "norm": 0.12205338970244183
          },
          {
            "block": 28,
            "module": "self_attn.v_proj",
            "norm": 0.061251305700641294
          },
          {
            "block": 29,
            "module": "self_attn.q_proj",
            "norm": 0.038161316725884874
          },
          {
            "block": 29,
            "module": "self_attn.v_proj",
            "norm": 0.08159817656399243
          }
        ],
        "blocks": [
          0,
          1,
          2,
          3,
          4,
          5,
          6,
          7,
          8,
          9,
          10,
          11,
          12,
          13,
          14,
          15,
          16,
          17,
          18,
          19,
          20,
          21,
          22,
          23,
          24,
          25,
          26,
          27,
          28,
          29
        ],
        "basis": "gradient supplied to optimizer (after clipping)"
      },
      "optimizer": {
        "step": 6,
        "weight_norm": 2.315000993812341,
        "update_norm": 0.001588543747648025,
        "gradient_norm": 0.16359492932457084,
        "update_to_weight": 0.000686195708724951,
        "effective_lr": 0.009710226070004706,
        "descent_alignment": 0.3106366013450762,
        "scheduled_lr": null,
        "basis": "actual parameter delta; gradient supplied to optimizer; includes decay and wrappers",
        "groups": [
          {
            "lr": 1.6666666666666664e-05,
            "parameters": 15360
          }
        ]
      },
      "terrain": {
        "request": "torch-orpo-keep_start",
        "step": 1,
        "x": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "y": [
          -0.05,
          -0.025,
          0.0,
          0.025,
          0.05
        ],
        "loss": [
          [
            0.9480876326560974,
            0.9480880498886108,
            0.9480873346328735,
            0.9480869174003601,
            0.948086678981781
          ],
          [
            0.948088526725769,
            0.9480881690979004,
            0.9480873942375183,
            0.9480870366096497,
            0.9480867981910706
          ],
          [
            0.9480888247489929,
            0.9480882883071899,
            0.9480879306793213,
            0.9480878114700317,
            0.948086678981781
          ],
          [
            0.9480890035629272,
            0.9480885863304138,
            0.9480882883071899,
            0.9480880498886108,
            0.948087215423584
          ],
          [
            0.948090136051178,
            0.9480892419815063,
            0.9480882287025452,
            0.9480882287025452,
            0.9480880498886108
          ]
        ],
        "batch_key": "db28defaac91245c",
        "forwards": 25,
        "seed": 17,
        "basis": "fixed diagnostic row NLL; trainable tensors; row-normalised Gaussian directions",
        "source": "https://arxiv.org/abs/1712.09913",
        "zero_filters": "unchanged",
        "biases": "unchanged",
        "seconds": 0.5747428750037216
      },
      "run_budget": {
        "parts": [
          {
            "key": "weights",
            "label": "Weights as loaded",
            "gb": 0.5011074542999268
          },
          {
            "key": "adapter",
            "label": "Trainable parameters",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "gradients",
            "label": "Gradients",
            "gb": 5.7220458984375e-05
          },
          {
            "key": "optimizer",
            "label": "Optimizer state",
            "gb": 0.00011444091796875
          },
          {
            "key": "activations",
            "label": "Activations and backward graph",
            "gb": 0.01611328125
          },
          {
            "key": "method",
            "label": "Method overhead",
            "gb": 0.01611328125
          },
          {
            "key": "validation",
            "label": "Validation excess",
            "gb": 0.0
          },
          {
            "key": "cache",
            "label": "Retained allocator cache",
            "gb": 0.0
          },
          {
            "key": "recovery",
            "label": "Committed recovery state",
            "gb": 0.0
          },
          {
            "key": "runtime",
            "label": "Runtime and workspaces",
            "gb": 0.542831063270569
          }
        ],
        "basis": "run-spec estimate",
        "peak_gb": 1.076393961906433
      },
      "memory": [
        {
          "step": null,
          "memory": {
            "backend": "mps",
            "active_bytes": 539350784,
            "peak_bytes": 588572928,
            "cache_bytes": 609577216,
            "rss_bytes": 644612096,
            "swap_delta_bytes": 0,
            "wired_bytes": 4419354624,
            "available_bytes": 5300150272,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3727202048,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 1,
          "memory": {
            "backend": "mps",
            "active_bytes": 539234304,
            "peak_bytes": 588572928,
            "cache_bytes": 592916480,
            "rss_bytes": 737656832,
            "swap_delta_bytes": 0,
            "wired_bytes": 4150509568,
            "available_bytes": 5571280896,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3727202048,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 2,
          "memory": {
            "backend": "mps",
            "active_bytes": 539232256,
            "peak_bytes": 588572928,
            "cache_bytes": 593967104,
            "rss_bytes": 739344384,
            "swap_delta_bytes": 0,
            "wired_bytes": 4091019264,
            "available_bytes": 5629009920,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3727202048,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 3,
          "memory": {
            "backend": "mps",
            "active_bytes": 539232256,
            "peak_bytes": 588572928,
            "cache_bytes": 593967104,
            "rss_bytes": 739426304,
            "swap_delta_bytes": 0,
            "wired_bytes": 4096589824,
            "available_bytes": 5623070720,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3727202048,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 4,
          "memory": {
            "backend": "mps",
            "active_bytes": 539232256,
            "peak_bytes": 588572928,
            "cache_bytes": 593967104,
            "rss_bytes": 739426304,
            "swap_delta_bytes": 0,
            "wired_bytes": 4096720896,
            "available_bytes": 5637513216,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3727202048,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 5,
          "memory": {
            "backend": "mps",
            "active_bytes": 539232256,
            "peak_bytes": 588572928,
            "cache_bytes": 593967104,
            "rss_bytes": 739491840,
            "swap_delta_bytes": 0,
            "wired_bytes": 4097048576,
            "available_bytes": 5626781696,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3727202048,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        },
        {
          "step": 6,
          "memory": {
            "backend": "mps",
            "active_bytes": 539232256,
            "peak_bytes": 588572928,
            "cache_bytes": 593967104,
            "rss_bytes": 739606528,
            "swap_delta_bytes": 0,
            "wired_bytes": 4096770048,
            "available_bytes": 5631852544,
            "reserve_bytes": 2147483648,
            "limit_bytes": 3727202048,
            "peak_basis": "observed at 5 ms intervals; lower bound"
          }
        }
      ],
      "final_kind": "done",
      "events_sha256": "ed87d2e21122a3bccd78ba95c9f6f140dbce539eed24b7608507fd53d96c092b"
    }
  ],
  "browser": {
    "checks": [
      "Sample real event rendering",
      "Flow real event rendering",
      "Optimizer real event rendering",
      "Terrain real event rendering",
      "Path real event rendering",
      "Relief real event rendering",
      "memory run-spec stack with measured overlays",
      "100k points bounded; extrema retained; no missing-gradient proxy",
      "sample cadence/token cap and terrain request payloads (intercepted)",
      "detailed hover note with display mathematics",
      "Still mode pauses flow motion",
      "chart updates retain the reader’s scroll position",
      "legacy unavailable values remain empty"
    ],
    "errors": [],
    "audit": [
      {
        "mode": "Sample",
        "bodyOverflow": false,
        "overflow": false,
        "nodes": [
          {
            "cls": "rv-bar",
            "right": -23.515625,
            "bottom": -317.1875
          },
          {
            "cls": "p9 reading",
            "right": -23.515625,
            "bottom": -19.015625
          }
        ]
      },
      {
        "mode": "Flow",
        "bodyOverflow": false,
        "overflow": false,
        "nodes": [
          {
            "cls": "rv-bar",
            "right": -23.515625,
            "bottom": -317.1875
          },
          {
            "cls": "p9 reading",
            "right": -23.515625,
            "bottom": -19.015625
          }
        ]
      },
      {
        "mode": "Optimizer",
        "bodyOverflow": false,
        "overflow": false,
        "nodes": [
          {
            "cls": "rv-bar",
            "right": -23.515625,
            "bottom": -317.1875
          },
          {
            "cls": "p9 reading",
            "right": -23.515625,
            "bottom": -19.015625
          }
        ]
      },
      {
        "mode": "Terrain",
        "bodyOverflow": false,
        "overflow": false,
        "nodes": [
          {
            "cls": "rv-bar",
            "right": -23.515625,
            "bottom": -317.1875
          },
          {
            "cls": "p9",
            "right": -23.515625,
            "bottom": -164.4765625
          },
          {
            "cls": "rv-stage",
            "right": -23.515625,
            "bottom": -72.171875
          },
          {
            "cls": "rv-note",
            "right": -23.515625,
            "bottom": -19.015625
          }
        ]
      },
      {
        "mode": "Path",
        "bodyOverflow": false,
        "overflow": false,
        "nodes": [
          {
            "cls": "rv-bar",
            "right": -23.515625,
            "bottom": -190.40625
          },
          {
            "cls": "rv-stage",
            "right": -23.515625,
            "bottom": -77.7890625
          },
          {
            "cls": "rv-note",
            "right": -23.515625,
            "bottom": -0.3046875
          }
        ]
      },
      {
        "mode": "Relief",
        "bodyOverflow": false,
        "overflow": false,
        "nodes": [
          {
            "cls": "rv-bar",
            "right": -23.515625,
            "bottom": -231.328125
          },
          {
            "cls": "rv-stage",
            "right": -23.515625,
            "bottom": -96.5
          },
          {
            "cls": "rv-note",
            "right": -23.515625,
            "bottom": -19.015625
          }
        ]
      }
    ],
    "source": "/tmp/p9-real-mlx-sft-drop-events.json"
  },
  "source_sha256": {
    "local_mlx/bistro_local/web/js/runviews.js": "998be7d50062ba4b34e762ee81630071eae523f1087e948d0534fde33f8a4d72",
    "local_mlx/bistro_local/web/js/scene3d.js": "c90d0c1681252233c95d739721c68c8164ffe762fcb8e0e469e931ca7de3e64d",
    "local_mlx/bistro_local/web/js/atelier/run_instruments.js": "94efc9a3847db12e59310940b976740933d91127cea4754127e4ff6c0d14852e",
    "local_mlx/bistro_local/web/js/atelier/run_charts.js": "356ab062a6762252e1491d03ef3172621b753c542465f587857232d1d220f115",
    "local_mlx/bistro_local/web/js/atelier/run_browser.js": "7f15cc995d3682748f875aa5974248eeded2eaae5db404dc2c50fc472e31fccf",
    "local_mlx/bistro_local/train/api.py": "a47766a6a07fe7d010e730ccd5407ad4561558059f5df4dc3f9e03e94c4b7553",
    "local_mlx/bistro_local/train/runner.py": "5cc57b05ad854977aa522480c3f483d84c54233f52b96bdad30e888e7e45f98c",
    "local_mlx/bistro_local/train/memory.py": "6fd865554158667a2158f16aafe2b5a8e638ae2aece7f86137aef86dbaa5bddd",
    "local_mlx/bistro_local/train/mlx_entry.py": "437d9c76142e589eeb6ff5eceb536caeded447a9c86932c178fe4512861673fa",
    "local_mlx/bistro_local/train/instruments.py": "3fd0081e974039b9e90ce4fdb70d855a1333a57eb23f3b0262ae958c8ded922d",
    "local_mlx/bistro_local/train/instruments_torch.py": "8fc73edf1ac8c5d4aae1e2ad1f97ad18198a1209aaeaab77f3075b08d7c11781",
    "local_mlx/bistro_local/train/instruments_mlx.py": "cc9f59b6f918a9af2ea2a1f7417d3e28fd6e0a6ae09942a09c12c1027e2398cd",
    "local_mlx/bistro_local/train/instruments_check.py": "7d4cd987bea4ef221c57b5b37ca1748a18c3e5debf349e7405094841eb62317a",
    "local_mlx/bistro_local/train/instruments_replay.py": "b73303ba663b5a6b9102e957faf04b644013575b4750da3a663f355d0cb07b88"
  }
};
