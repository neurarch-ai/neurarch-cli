// AUTO-GENERATED from the historical buildBlockUnit switch by
// _genBlockUnits.gen.test.ts. The built-in blocks are now data (unified with the
// customBlockStorage representation); edit here, not a code switch. Correctness
// is pinned by blockLibrary.test.ts's structural snapshot.
import type { BlockSpecNode, BlockSpecEdge } from './blockSpec';

export interface BlockUnitDef {
  name: string;
  color: string;
  comps: BlockSpecNode[];
  conns: BlockSpecEdge[];
}

export const BLOCK_UNITS: Record<string, BlockUnitDef> = {
  "linear-regression": {
    "name": "Linear Regression",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "inp",
        "type": "input",
        "name": "input",
        "params": {
          "shape": [
            1
          ]
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "lin",
        "type": "linear",
        "name": "linear",
        "params": {
          "outFeatures": 1,
          "bias": true
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "out",
        "type": "output",
        "name": "output",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "inp",
        "to": "lin"
      },
      {
        "from": "lin",
        "to": "out"
      }
    ]
  },
  "logistic-regression": {
    "name": "Logistic Regression",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "inp",
        "type": "input",
        "name": "input",
        "params": {
          "shape": [
            10
          ]
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "lin",
        "type": "linear",
        "name": "linear",
        "params": {
          "outFeatures": 1,
          "bias": true
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "sig",
        "type": "sigmoid",
        "name": "sigmoid",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "out",
        "type": "output",
        "name": "output",
        "params": {},
        "x": 0,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "inp",
        "to": "lin"
      },
      {
        "from": "lin",
        "to": "sig"
      },
      {
        "from": "sig",
        "to": "out"
      }
    ]
  },
  "mlp": {
    "name": "MLP (3-layer)",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "inp",
        "type": "input",
        "name": "input",
        "params": {
          "shape": [
            128
          ]
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "l1",
        "type": "linear",
        "name": "linear_1",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "d1",
        "type": "dropout",
        "name": "dropout",
        "params": {
          "p": 0.3
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "l2",
        "type": "linear",
        "name": "linear_2",
        "params": {
          "outFeatures": 128,
          "bias": true
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "r2",
        "type": "relu",
        "name": "relu_2",
        "params": {},
        "x": 0,
        "y": 700
      },
      {
        "id": "l3",
        "type": "linear",
        "name": "linear_3",
        "params": {
          "outFeatures": 10,
          "bias": true
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "out",
        "type": "output",
        "name": "output",
        "params": {},
        "x": 0,
        "y": 980
      }
    ],
    "conns": [
      {
        "from": "inp",
        "to": "l1"
      },
      {
        "from": "l1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "d1"
      },
      {
        "from": "d1",
        "to": "l2"
      },
      {
        "from": "l2",
        "to": "r2"
      },
      {
        "from": "r2",
        "to": "l3"
      },
      {
        "from": "l3",
        "to": "out"
      }
    ]
  },
  "softmax-classifier": {
    "name": "Softmax Classifier",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "lin",
        "type": "linear",
        "name": "classifier",
        "params": {
          "outFeatures": 10,
          "bias": true
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "sm",
        "type": "softmax",
        "name": "softmax",
        "params": {
          "dim": 1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "out",
        "type": "output",
        "name": "output",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "lin",
        "to": "sm"
      },
      {
        "from": "sm",
        "to": "out"
      }
    ]
  },
  "conv-bn-relu": {
    "name": "ConvBNReLU",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "conv",
        "type": "conv2d",
        "name": "conv",
        "params": {
          "inChannels": 64,
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "bn",
        "type": "batchNorm",
        "name": "bn",
        "params": {
          "numFeatures": 64
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "relu",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "conv",
        "to": "bn"
      },
      {
        "from": "bn",
        "to": "relu"
      }
    ]
  },
  "resnet-block": {
    "name": "ResNet Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "c1",
        "type": "conv2d",
        "name": "conv_1",
        "params": {
          "inChannels": 64,
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 1,
          "stride": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "b1",
        "type": "batchNorm",
        "name": "bn_1",
        "params": {
          "numFeatures": 64
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "c2",
        "type": "conv2d",
        "name": "conv_2",
        "params": {
          "inChannels": 64,
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 1,
          "stride": 1
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "b2",
        "type": "batchNorm",
        "name": "bn_2",
        "params": {
          "numFeatures": 64
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "add",
        "type": "add",
        "name": "add",
        "params": {},
        "x": 0,
        "y": 700
      },
      {
        "id": "r2",
        "type": "relu",
        "name": "relu_2",
        "params": {},
        "x": 0,
        "y": 840
      }
    ],
    "conns": [
      {
        "from": "c1",
        "to": "b1"
      },
      {
        "from": "b1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "c2"
      },
      {
        "from": "c2",
        "to": "b2"
      },
      {
        "from": "b2",
        "to": "add"
      },
      {
        "from": "c1",
        "to": "add"
      },
      {
        "from": "add",
        "to": "r2"
      }
    ]
  },
  "bottleneck-block": {
    "name": "Bottleneck Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "c1",
        "type": "conv2d",
        "name": "conv_1x1_in",
        "params": {
          "inChannels": 256,
          "outChannels": 64,
          "kernelSize": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "b1",
        "type": "batchNorm",
        "name": "bn_1",
        "params": {
          "numFeatures": 64
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "c2",
        "type": "conv2d",
        "name": "conv_3x3",
        "params": {
          "inChannels": 64,
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "b2",
        "type": "batchNorm",
        "name": "bn_2",
        "params": {
          "numFeatures": 64
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "r2",
        "type": "relu",
        "name": "relu_2",
        "params": {},
        "x": 0,
        "y": 700
      },
      {
        "id": "c3",
        "type": "conv2d",
        "name": "conv_1x1_out",
        "params": {
          "inChannels": 64,
          "outChannels": 256,
          "kernelSize": 1
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "b3",
        "type": "batchNorm",
        "name": "bn_3",
        "params": {
          "numFeatures": 256
        },
        "x": 0,
        "y": 980
      },
      {
        "id": "add",
        "type": "add",
        "name": "add",
        "params": {},
        "x": 0,
        "y": 1120
      }
    ],
    "conns": [
      {
        "from": "c1",
        "to": "b1"
      },
      {
        "from": "b1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "c2"
      },
      {
        "from": "c2",
        "to": "b2"
      },
      {
        "from": "b2",
        "to": "r2"
      },
      {
        "from": "r2",
        "to": "c3"
      },
      {
        "from": "c3",
        "to": "b3"
      },
      {
        "from": "b3",
        "to": "add"
      },
      {
        "from": "c1",
        "to": "add"
      }
    ]
  },
  "inception-module": {
    "name": "Inception Module",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "p1",
        "type": "conv2d",
        "name": "conv_1x1",
        "params": {
          "inChannels": 256,
          "outChannels": 64,
          "kernelSize": 1
        },
        "x": -280,
        "y": 0
      },
      {
        "id": "p2a",
        "type": "conv2d",
        "name": "conv_1x1_3",
        "params": {
          "inChannels": 256,
          "outChannels": 96,
          "kernelSize": 1
        },
        "x": -90,
        "y": 0
      },
      {
        "id": "p2b",
        "type": "conv2d",
        "name": "conv_3x3",
        "params": {
          "inChannels": 96,
          "outChannels": 128,
          "kernelSize": 3,
          "padding": 1
        },
        "x": -90,
        "y": 140
      },
      {
        "id": "p3a",
        "type": "conv2d",
        "name": "conv_1x1_5",
        "params": {
          "inChannels": 256,
          "outChannels": 16,
          "kernelSize": 1
        },
        "x": 90,
        "y": 0
      },
      {
        "id": "p3b",
        "type": "conv2d",
        "name": "conv_5x5",
        "params": {
          "inChannels": 16,
          "outChannels": 32,
          "kernelSize": 5,
          "padding": 2
        },
        "x": 90,
        "y": 140
      },
      {
        "id": "p4a",
        "type": "maxpool2d",
        "name": "maxpool",
        "params": {
          "kernelSize": 3,
          "padding": 1,
          "stride": 1
        },
        "x": 280,
        "y": 0
      },
      {
        "id": "p4b",
        "type": "conv2d",
        "name": "conv_1x1_pool",
        "params": {
          "inChannels": 256,
          "outChannels": 32,
          "kernelSize": 1
        },
        "x": 280,
        "y": 140
      },
      {
        "id": "cat",
        "type": "concatenate",
        "name": "concat",
        "params": {
          "dim": 1
        },
        "x": 0,
        "y": 350
      }
    ],
    "conns": [
      {
        "from": "p2a",
        "to": "p2b"
      },
      {
        "from": "p3a",
        "to": "p3b"
      },
      {
        "from": "p4a",
        "to": "p4b"
      },
      {
        "from": "p1",
        "to": "cat"
      },
      {
        "from": "p2b",
        "to": "cat"
      },
      {
        "from": "p3b",
        "to": "cat"
      },
      {
        "from": "p4b",
        "to": "cat"
      }
    ]
  },
  "depthwise-sep-block": {
    "name": "Depthwise Sep Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "dw",
        "type": "depthwiseConv2d",
        "name": "depthwise",
        "params": {
          "inChannels": 32,
          "kernelSize": 3,
          "padding": 1,
          "stride": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "b1",
        "type": "batchNorm",
        "name": "bn_dw",
        "params": {
          "numFeatures": 32
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu_dw",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "pw",
        "type": "conv2d",
        "name": "pointwise",
        "params": {
          "inChannels": 32,
          "outChannels": 64,
          "kernelSize": 1
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "b2",
        "type": "batchNorm",
        "name": "bn_pw",
        "params": {
          "numFeatures": 64
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "r2",
        "type": "relu",
        "name": "relu_pw",
        "params": {},
        "x": 0,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "dw",
        "to": "b1"
      },
      {
        "from": "b1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "pw"
      },
      {
        "from": "pw",
        "to": "b2"
      },
      {
        "from": "b2",
        "to": "r2"
      }
    ]
  },
  "attention-block": {
    "name": "Attention Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "ln",
        "type": "layerNorm",
        "name": "ln_attn",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "mha",
        "type": "multiHeadAttention",
        "name": "mha",
        "params": {
          "embedDim": 512,
          "numHeads": 8,
          "dropout": 0.1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "ln",
        "to": "mha"
      },
      {
        "from": "mha",
        "to": "add"
      }
    ]
  },
  "ffn-block": {
    "name": "FFN Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "ln",
        "type": "layerNorm",
        "name": "ln_ffn",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "ffn",
        "params": {
          "dModel": 512,
          "dff": 2048,
          "dropout": 0.1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "ln",
        "to": "ff"
      },
      {
        "from": "ff",
        "to": "add"
      }
    ]
  },
  "transformer-layer": {
    "name": "Transformer Layer",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "ln1",
        "type": "layerNorm",
        "name": "ln_1",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "mha",
        "type": "multiHeadAttention",
        "name": "mha",
        "params": {
          "embedDim": 512,
          "numHeads": 8,
          "dropout": 0.1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "add1",
        "type": "add",
        "name": "add_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "ln2",
        "type": "layerNorm",
        "name": "ln_2",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "ffn",
        "params": {
          "dModel": 512,
          "dff": 2048,
          "dropout": 0.1
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "add2",
        "type": "add",
        "name": "add_2",
        "params": {},
        "x": 0,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "ln1",
        "to": "mha"
      },
      {
        "from": "mha",
        "to": "add1"
      },
      {
        "from": "add1",
        "to": "ln2"
      },
      {
        "from": "ln2",
        "to": "ff"
      },
      {
        "from": "ff",
        "to": "add2"
      }
    ]
  },
  "cross-attention-block": {
    "name": "Cross-Attention Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "ln",
        "type": "layerNorm",
        "name": "ln_cross",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "mha",
        "type": "multiHeadAttention",
        "name": "cross_attn",
        "params": {
          "embedDim": 512,
          "numHeads": 8,
          "dropout": 0.1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "ln",
        "to": "mha"
      },
      {
        "from": "mha",
        "to": "add"
      }
    ]
  },
  "lstm-encoder": {
    "name": "LSTM Encoder",
    "color": "#65a30d",
    "comps": [
      {
        "id": "emb",
        "type": "embedding",
        "name": "embedding",
        "params": {
          "numEmbeddings": 10000,
          "embeddingDim": 256
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "lstm",
        "type": "lstm",
        "name": "lstm",
        "params": {
          "inputSize": 256,
          "hiddenSize": 512,
          "numLayers": 2,
          "bidirectional": false,
          "dropout": 0.1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "lin",
        "type": "linear",
        "name": "projection",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "emb",
        "to": "lstm"
      },
      {
        "from": "lstm",
        "to": "lin"
      }
    ]
  },
  "bilstm-encoder": {
    "name": "BiLSTM Encoder",
    "color": "#65a30d",
    "comps": [
      {
        "id": "emb",
        "type": "embedding",
        "name": "embedding",
        "params": {
          "numEmbeddings": 10000,
          "embeddingDim": 256
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "lstm",
        "type": "bidirectionalLSTM",
        "name": "bilstm",
        "params": {
          "inputSize": 256,
          "hiddenSize": 256,
          "numLayers": 2,
          "dropout": 0.1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "lin",
        "type": "linear",
        "name": "projection",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "emb",
        "to": "lstm"
      },
      {
        "from": "lstm",
        "to": "lin"
      }
    ]
  },
  "two-tower": {
    "name": "Two Tower Model",
    "color": "#f59e0b",
    "comps": [
      {
        "id": "u_emb",
        "type": "embedding",
        "name": "user_embedding",
        "params": {
          "numEmbeddings": 100000,
          "embeddingDim": 128
        },
        "x": -200,
        "y": 0
      },
      {
        "id": "u_lin",
        "type": "linear",
        "name": "user_linear",
        "params": {
          "outFeatures": 64,
          "bias": true
        },
        "x": -200,
        "y": 140
      },
      {
        "id": "u_rel",
        "type": "relu",
        "name": "user_relu",
        "params": {},
        "x": -200,
        "y": 280
      },
      {
        "id": "i_emb",
        "type": "embedding",
        "name": "item_embedding",
        "params": {
          "numEmbeddings": 500000,
          "embeddingDim": 128
        },
        "x": 200,
        "y": 0
      },
      {
        "id": "i_lin",
        "type": "linear",
        "name": "item_linear",
        "params": {
          "outFeatures": 64,
          "bias": true
        },
        "x": 200,
        "y": 140
      },
      {
        "id": "i_rel",
        "type": "relu",
        "name": "item_relu",
        "params": {},
        "x": 200,
        "y": 280
      },
      {
        "id": "dot",
        "type": "add",
        "name": "dot_product",
        "params": {},
        "x": 0,
        "y": 490
      },
      {
        "id": "sig",
        "type": "sigmoid",
        "name": "score",
        "params": {},
        "x": 0,
        "y": 630
      },
      {
        "id": "out",
        "type": "output",
        "name": "output",
        "params": {},
        "x": 0,
        "y": 770
      }
    ],
    "conns": [
      {
        "from": "u_emb",
        "to": "u_lin"
      },
      {
        "from": "u_lin",
        "to": "u_rel"
      },
      {
        "from": "u_rel",
        "to": "dot"
      },
      {
        "from": "i_emb",
        "to": "i_lin"
      },
      {
        "from": "i_lin",
        "to": "i_rel"
      },
      {
        "from": "i_rel",
        "to": "dot"
      },
      {
        "from": "dot",
        "to": "sig"
      },
      {
        "from": "sig",
        "to": "out"
      }
    ]
  },
  "autoencoder": {
    "name": "Autoencoder",
    "color": "#f59e0b",
    "comps": [
      {
        "id": "inp",
        "type": "input",
        "name": "input",
        "params": {
          "shape": [
            784
          ]
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "e1",
        "type": "linear",
        "name": "encoder_1",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "er1",
        "type": "relu",
        "name": "enc_relu_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "e2",
        "type": "linear",
        "name": "latent",
        "params": {
          "outFeatures": 64,
          "bias": true
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "d1",
        "type": "linear",
        "name": "decoder_1",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "dr1",
        "type": "relu",
        "name": "dec_relu_1",
        "params": {},
        "x": 0,
        "y": 700
      },
      {
        "id": "d2",
        "type": "linear",
        "name": "decoder_2",
        "params": {
          "outFeatures": 784,
          "bias": true
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "out",
        "type": "output",
        "name": "output",
        "params": {},
        "x": 0,
        "y": 980
      }
    ],
    "conns": [
      {
        "from": "inp",
        "to": "e1"
      },
      {
        "from": "e1",
        "to": "er1"
      },
      {
        "from": "er1",
        "to": "e2"
      },
      {
        "from": "e2",
        "to": "d1"
      },
      {
        "from": "d1",
        "to": "dr1"
      },
      {
        "from": "dr1",
        "to": "d2"
      },
      {
        "from": "d2",
        "to": "out"
      }
    ]
  },
  "vae-encoder": {
    "name": "VAE Encoder",
    "color": "#f59e0b",
    "comps": [
      {
        "id": "enc",
        "type": "linear",
        "name": "encoder",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "h",
        "type": "relu",
        "name": "enc_relu",
        "params": {},
        "x": 0,
        "y": 140
      },
      {
        "id": "mu",
        "type": "linear",
        "name": "mu_head",
        "params": {
          "outFeatures": 32,
          "bias": true
        },
        "x": -160,
        "y": 280
      },
      {
        "id": "logv",
        "type": "linear",
        "name": "logvar_head",
        "params": {
          "outFeatures": 32,
          "bias": true
        },
        "x": 160,
        "y": 280
      },
      {
        "id": "add",
        "type": "add",
        "name": "reparameterize",
        "params": {},
        "x": 0,
        "y": 490
      }
    ],
    "conns": [
      {
        "from": "enc",
        "to": "h"
      },
      {
        "from": "h",
        "to": "mu"
      },
      {
        "from": "h",
        "to": "logv"
      },
      {
        "from": "mu",
        "to": "add"
      },
      {
        "from": "logv",
        "to": "add"
      }
    ]
  },
  "se-block": {
    "name": "SE Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "gap",
        "type": "globalAvgPool2d",
        "name": "squeeze",
        "params": {},
        "x": 0,
        "y": 0
      },
      {
        "id": "fc1",
        "type": "linear",
        "name": "fc_reduce",
        "params": {
          "outFeatures": 16,
          "bias": false
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "fc2",
        "type": "linear",
        "name": "fc_expand",
        "params": {
          "outFeatures": 256,
          "bias": false
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "sig",
        "type": "sigmoid",
        "name": "excitation",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "add",
        "type": "add",
        "name": "scale",
        "params": {},
        "x": 0,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "gap",
        "to": "fc1"
      },
      {
        "from": "fc1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "fc2"
      },
      {
        "from": "fc2",
        "to": "sig"
      },
      {
        "from": "sig",
        "to": "add"
      }
    ]
  },
  "mbconv-block": {
    "name": "MBConv Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "e",
        "type": "conv2d",
        "name": "expand_1x1",
        "params": {
          "inChannels": 32,
          "outChannels": 192,
          "kernelSize": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "b1",
        "type": "batchNorm",
        "name": "bn_expand",
        "params": {
          "numFeatures": 192
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu6_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "dw",
        "type": "depthwiseConv2d",
        "name": "depthwise",
        "params": {
          "inChannels": 192,
          "kernelSize": 3,
          "padding": 1,
          "stride": 1
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "b2",
        "type": "batchNorm",
        "name": "bn_dw",
        "params": {
          "numFeatures": 192
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "r2",
        "type": "relu",
        "name": "relu6_2",
        "params": {},
        "x": 0,
        "y": 700
      },
      {
        "id": "p",
        "type": "conv2d",
        "name": "project_1x1",
        "params": {
          "inChannels": 192,
          "outChannels": 32,
          "kernelSize": 1
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "b3",
        "type": "batchNorm",
        "name": "bn_proj",
        "params": {
          "numFeatures": 32
        },
        "x": 0,
        "y": 980
      },
      {
        "id": "add",
        "type": "add",
        "name": "skip",
        "params": {},
        "x": 0,
        "y": 1120
      }
    ],
    "conns": [
      {
        "from": "e",
        "to": "b1"
      },
      {
        "from": "b1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "dw"
      },
      {
        "from": "dw",
        "to": "b2"
      },
      {
        "from": "b2",
        "to": "r2"
      },
      {
        "from": "r2",
        "to": "p"
      },
      {
        "from": "p",
        "to": "b3"
      },
      {
        "from": "b3",
        "to": "add"
      },
      {
        "from": "e",
        "to": "add"
      }
    ]
  },
  "unet-skip-block": {
    "name": "U-Net Skip Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "up",
        "type": "upsample",
        "name": "upsample",
        "params": {
          "scaleFactor": 2,
          "mode": "bilinear"
        },
        "x": -100,
        "y": 0
      },
      {
        "id": "cat",
        "type": "concatenate",
        "name": "concat_skip",
        "params": {
          "dim": 1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "c1",
        "type": "conv2d",
        "name": "conv_1",
        "params": {
          "inChannels": 256,
          "outChannels": 128,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "b1",
        "type": "batchNorm",
        "name": "bn_1",
        "params": {
          "numFeatures": 128
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu_1",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "c2",
        "type": "conv2d",
        "name": "conv_2",
        "params": {
          "inChannels": 128,
          "outChannels": 128,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 700
      },
      {
        "id": "b2",
        "type": "batchNorm",
        "name": "bn_2",
        "params": {
          "numFeatures": 128
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "r2",
        "type": "relu",
        "name": "relu_2",
        "params": {},
        "x": 0,
        "y": 980
      }
    ],
    "conns": [
      {
        "from": "up",
        "to": "cat"
      },
      {
        "from": "cat",
        "to": "c1"
      },
      {
        "from": "c1",
        "to": "b1"
      },
      {
        "from": "b1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "c2"
      },
      {
        "from": "c2",
        "to": "b2"
      },
      {
        "from": "b2",
        "to": "r2"
      }
    ]
  },
  "causal-attention-block": {
    "name": "Causal Attn Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "ln",
        "type": "layerNorm",
        "name": "ln_causal",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "mha",
        "type": "multiHeadAttention",
        "name": "causal_mha",
        "params": {
          "embedDim": 512,
          "numHeads": 8,
          "dropout": 0.1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "ln",
        "to": "mha"
      },
      {
        "from": "mha",
        "to": "add"
      }
    ]
  },
  "gqa-block": {
    "name": "GQA Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "ln",
        "type": "layerNorm",
        "name": "ln_gqa",
        "params": {
          "normalizedShape": 4096
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "gqa",
        "type": "multiHeadAttention",
        "name": "gqa",
        "params": {
          "embedDim": 4096,
          "numHeads": 32,
          "dropout": 0
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "ln",
        "to": "gqa"
      },
      {
        "from": "gqa",
        "to": "add"
      }
    ]
  },
  "moe-block": {
    "name": "MoE Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "ln",
        "type": "layerNorm",
        "name": "ln_moe",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "rtr",
        "type": "linear",
        "name": "router",
        "params": {
          "outFeatures": 8,
          "bias": false
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "gate",
        "type": "softmax",
        "name": "top_k_gate",
        "params": {
          "dim": 1
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "e1",
        "type": "feedForward",
        "name": "expert_1",
        "params": {
          "dModel": 512,
          "dff": 2048,
          "dropout": 0
        },
        "x": -170,
        "y": 420
      },
      {
        "id": "e2",
        "type": "feedForward",
        "name": "expert_2",
        "params": {
          "dModel": 512,
          "dff": 2048,
          "dropout": 0
        },
        "x": 170,
        "y": 420
      },
      {
        "id": "mix",
        "type": "add",
        "name": "weighted_sum",
        "params": {},
        "x": 0,
        "y": 630
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 770
      }
    ],
    "conns": [
      {
        "from": "ln",
        "to": "rtr"
      },
      {
        "from": "rtr",
        "to": "gate"
      },
      {
        "from": "gate",
        "to": "e1"
      },
      {
        "from": "gate",
        "to": "e2"
      },
      {
        "from": "e1",
        "to": "mix"
      },
      {
        "from": "e2",
        "to": "mix"
      },
      {
        "from": "mix",
        "to": "add"
      }
    ]
  },
  "lora-block": {
    "name": "LoRA Adapter",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "down",
        "type": "linear",
        "name": "lora_A",
        "params": {
          "outFeatures": 8,
          "bias": false
        },
        "x": -150,
        "y": 0
      },
      {
        "id": "up",
        "type": "linear",
        "name": "lora_B",
        "params": {
          "outFeatures": 768,
          "bias": false
        },
        "x": -150,
        "y": 140
      },
      {
        "id": "add",
        "type": "add",
        "name": "lora_add",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "down",
        "to": "up"
      },
      {
        "from": "up",
        "to": "add"
      }
    ]
  },
  "conformer-block": {
    "name": "Conformer Block",
    "color": "#65a30d",
    "comps": [
      {
        "id": "ln0",
        "type": "layerNorm",
        "name": "ln_pre",
        "params": {
          "normalizedShape": 256
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "ff1",
        "type": "feedForward",
        "name": "ffn_half_1",
        "params": {
          "dModel": 256,
          "dff": 1024,
          "dropout": 0.1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "a1",
        "type": "add",
        "name": "add_ff1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "ln1",
        "type": "layerNorm",
        "name": "ln_attn",
        "params": {
          "normalizedShape": 256
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "mha",
        "type": "multiHeadAttention",
        "name": "rel_mha",
        "params": {
          "embedDim": 256,
          "numHeads": 4,
          "dropout": 0.1
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "a2",
        "type": "add",
        "name": "add_attn",
        "params": {},
        "x": 0,
        "y": 700
      },
      {
        "id": "dw",
        "type": "depthwiseConv1d",
        "name": "depthwise_conv1d",
        "params": {
          "channels": 256,
          "kernelSize": 31,
          "padding": 15
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "a3",
        "type": "add",
        "name": "add_conv",
        "params": {},
        "x": 0,
        "y": 980
      },
      {
        "id": "ff2",
        "type": "feedForward",
        "name": "ffn_half_2",
        "params": {
          "dModel": 256,
          "dff": 1024,
          "dropout": 0.1
        },
        "x": 0,
        "y": 1120
      },
      {
        "id": "ln2",
        "type": "layerNorm",
        "name": "ln_post",
        "params": {
          "normalizedShape": 256
        },
        "x": 0,
        "y": 1260
      }
    ],
    "conns": [
      {
        "from": "ln0",
        "to": "ff1"
      },
      {
        "from": "ff1",
        "to": "a1"
      },
      {
        "from": "a1",
        "to": "ln1"
      },
      {
        "from": "ln1",
        "to": "mha"
      },
      {
        "from": "mha",
        "to": "a2"
      },
      {
        "from": "a2",
        "to": "dw"
      },
      {
        "from": "dw",
        "to": "a3"
      },
      {
        "from": "a3",
        "to": "ff2"
      },
      {
        "from": "ff2",
        "to": "ln2"
      }
    ]
  },
  "gcn-block": {
    "name": "GCN Block",
    "color": "#3498db",
    "comps": [
      {
        "id": "gcn",
        "type": "graphConv",
        "name": "graph_conv",
        "params": {
          "inChannels": 64,
          "outChannels": 128
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "bn",
        "type": "batchNorm",
        "name": "bn",
        "params": {
          "numFeatures": 128
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "relu",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "drop",
        "type": "dropout",
        "name": "dropout",
        "params": {
          "p": 0.2
        },
        "x": 0,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "gcn",
        "to": "bn"
      },
      {
        "from": "bn",
        "to": "relu"
      },
      {
        "from": "relu",
        "to": "drop"
      }
    ]
  },
  "gat-block": {
    "name": "GAT Block",
    "color": "#3498db",
    "comps": [
      {
        "id": "gat",
        "type": "graphAttention",
        "name": "graph_attn",
        "params": {
          "inChannels": 64,
          "outChannels": 128,
          "heads": 4
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "bn",
        "type": "batchNorm",
        "name": "bn",
        "params": {
          "numFeatures": 128
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "relu",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "drop",
        "type": "dropout",
        "name": "dropout",
        "params": {
          "p": 0.2
        },
        "x": 0,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "gat",
        "to": "bn"
      },
      {
        "from": "bn",
        "to": "relu"
      },
      {
        "from": "relu",
        "to": "drop"
      }
    ]
  },
  "convnext-block": {
    "name": "ConvNeXt Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "dw",
        "type": "depthwiseConv2d",
        "name": "dw_conv7x7",
        "params": {
          "inChannels": 96,
          "kernelSize": 7,
          "padding": 3
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "ln",
        "type": "layerNorm",
        "name": "layer_norm",
        "params": {
          "normalizedShape": 96
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "l1",
        "type": "linear",
        "name": "expand_linear",
        "params": {
          "outFeatures": 384,
          "bias": true
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "gelu",
        "type": "gelu",
        "name": "gelu",
        "params": {},
        "x": 0,
        "y": 420
      },
      {
        "id": "l2",
        "type": "linear",
        "name": "contract_linear",
        "params": {
          "outFeatures": 96,
          "bias": true
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "add",
        "type": "add",
        "name": "skip",
        "params": {},
        "x": 0,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "dw",
        "to": "ln"
      },
      {
        "from": "ln",
        "to": "l1"
      },
      {
        "from": "l1",
        "to": "gelu"
      },
      {
        "from": "gelu",
        "to": "l2"
      },
      {
        "from": "l2",
        "to": "add"
      },
      {
        "from": "dw",
        "to": "add"
      }
    ]
  },
  "cbam-block": {
    "name": "CBAM Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "gap",
        "type": "globalAvgPool2d",
        "name": "gap",
        "params": {},
        "x": -80,
        "y": 0
      },
      {
        "id": "gmp",
        "type": "globalAvgPool2d",
        "name": "gmp",
        "params": {},
        "x": 80,
        "y": 0
      },
      {
        "id": "fc1",
        "type": "linear",
        "name": "fc_reduce",
        "params": {
          "outFeatures": 16,
          "bias": false
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "fc2",
        "type": "linear",
        "name": "fc_expand",
        "params": {
          "outFeatures": 256,
          "bias": false
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "sig1",
        "type": "sigmoid",
        "name": "ch_sig",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "add1",
        "type": "add",
        "name": "ch_scale",
        "params": {},
        "x": 0,
        "y": 700
      },
      {
        "id": "sig2",
        "type": "sigmoid",
        "name": "sp_sig",
        "params": {},
        "x": 0,
        "y": 840
      },
      {
        "id": "add2",
        "type": "add",
        "name": "sp_scale",
        "params": {},
        "x": 0,
        "y": 980
      }
    ],
    "conns": [
      {
        "from": "gap",
        "to": "fc1"
      },
      {
        "from": "gmp",
        "to": "fc1"
      },
      {
        "from": "fc1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "fc2"
      },
      {
        "from": "fc2",
        "to": "sig1"
      },
      {
        "from": "sig1",
        "to": "add1"
      },
      {
        "from": "add1",
        "to": "sig2"
      },
      {
        "from": "sig2",
        "to": "add2"
      }
    ]
  },
  "rope-attention-block": {
    "name": "RoPE Attention Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "rms",
        "type": "rmsNorm",
        "name": "rms_norm",
        "params": {
          "normalizedShape": 4096
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "rope",
        "type": "rope",
        "name": "rope",
        "params": {
          "dim": 128
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "gqa",
        "type": "multiHeadAttention",
        "name": "gqa",
        "params": {
          "embedDim": 4096,
          "numHeads": 32,
          "dropout": 0
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "rms",
        "to": "rope"
      },
      {
        "from": "rope",
        "to": "gqa"
      },
      {
        "from": "gqa",
        "to": "add"
      }
    ]
  },
  "swiglu-ffn-block": {
    "name": "SwiGLU FFN Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "rms",
        "type": "rmsNorm",
        "name": "rms_norm",
        "params": {
          "normalizedShape": 4096
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "swiglu",
        "type": "swiglu",
        "name": "swiglu",
        "params": {
          "inFeatures": 4096,
          "hiddenFeatures": 11008
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "rms",
        "to": "swiglu"
      },
      {
        "from": "swiglu",
        "to": "add"
      }
    ]
  },
  "vit-block": {
    "name": "ViT Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "pe",
        "type": "patchEmbed",
        "name": "patch_embed",
        "params": {
          "imgSize": 224,
          "patchSize": 16,
          "embedDim": 768
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "pos",
        "type": "positionalEncoding",
        "name": "pos_enc",
        "params": {
          "maxLen": 197,
          "embedDim": 768
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "ln1",
        "type": "layerNorm",
        "name": "ln_1",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "mha",
        "type": "multiHeadAttention",
        "name": "mha",
        "params": {
          "embedDim": 768,
          "numHeads": 12,
          "dropout": 0
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "a1",
        "type": "add",
        "name": "add_1",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "ln2",
        "type": "layerNorm",
        "name": "ln_2",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 700
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "mlp",
        "params": {
          "embedDim": 768,
          "ffDim": 3072,
          "dropout": 0
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "a2",
        "type": "add",
        "name": "add_2",
        "params": {},
        "x": 0,
        "y": 980
      }
    ],
    "conns": [
      {
        "from": "pe",
        "to": "pos"
      },
      {
        "from": "pos",
        "to": "ln1"
      },
      {
        "from": "ln1",
        "to": "mha"
      },
      {
        "from": "mha",
        "to": "a1"
      },
      {
        "from": "a1",
        "to": "ln2"
      },
      {
        "from": "ln2",
        "to": "ff"
      },
      {
        "from": "ff",
        "to": "a2"
      }
    ]
  },
  "gru-encoder": {
    "name": "GRU Encoder",
    "color": "#65a30d",
    "comps": [
      {
        "id": "emb",
        "type": "embedding",
        "name": "embedding",
        "params": {
          "numEmbeddings": 10000,
          "embeddingDim": 256
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "gru",
        "type": "gru",
        "name": "gru",
        "params": {
          "inputSize": 256,
          "hiddenSize": 512,
          "numLayers": 2,
          "bidirectional": false,
          "dropout": 0.1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "lin",
        "type": "linear",
        "name": "projection",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "emb",
        "to": "gru"
      },
      {
        "from": "gru",
        "to": "lin"
      }
    ]
  },
  "mamba-block": {
    "name": "Mamba Block",
    "color": "#65a30d",
    "comps": [
      {
        "id": "rms",
        "type": "rmsNorm",
        "name": "rms_norm",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "l1",
        "type": "linear",
        "name": "in_proj",
        "params": {
          "outFeatures": 1024,
          "bias": false
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "dw",
        "type": "conv1d",
        "name": "ssm_conv",
        "params": {
          "outChannels": 1024,
          "kernelSize": 4,
          "padding": 3
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "sil",
        "type": "swish",
        "name": "silu",
        "params": {},
        "x": 0,
        "y": 420
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "rms",
        "to": "l1"
      },
      {
        "from": "l1",
        "to": "dw"
      },
      {
        "from": "dw",
        "to": "sil"
      },
      {
        "from": "sil",
        "to": "add"
      },
      {
        "from": "rms",
        "to": "add"
      }
    ]
  },
  "contrastive-head": {
    "name": "Contrastive Head",
    "color": "#f59e0b",
    "comps": [
      {
        "id": "l1",
        "type": "linear",
        "name": "fc_1",
        "params": {
          "outFeatures": 2048,
          "bias": true
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "bn",
        "type": "batchNorm",
        "name": "bn",
        "params": {
          "numFeatures": 2048
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "l2",
        "type": "linear",
        "name": "fc_2",
        "params": {
          "outFeatures": 128,
          "bias": false
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "out",
        "type": "output",
        "name": "embedding",
        "params": {},
        "x": 0,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "l1",
        "to": "bn"
      },
      {
        "from": "bn",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "l2"
      },
      {
        "from": "l2",
        "to": "out"
      }
    ]
  },
  "decoder-layer": {
    "name": "Decoder Layer",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "ln1",
        "type": "layerNorm",
        "name": "ln_self",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "sa",
        "type": "causalAttention",
        "name": "self_attn",
        "params": {
          "embedDim": 512,
          "numHeads": 8
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "a1",
        "type": "add",
        "name": "add_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "ln2",
        "type": "layerNorm",
        "name": "ln_cross",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "ca",
        "type": "crossAttention",
        "name": "cross_attn",
        "params": {
          "embedDim": 512,
          "numHeads": 8
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "a2",
        "type": "add",
        "name": "add_2",
        "params": {},
        "x": 0,
        "y": 700
      },
      {
        "id": "ln3",
        "type": "layerNorm",
        "name": "ln_ffn",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "ffn",
        "params": {
          "dModel": 512,
          "dff": 2048
        },
        "x": 0,
        "y": 980
      },
      {
        "id": "a3",
        "type": "add",
        "name": "add_3",
        "params": {},
        "x": 0,
        "y": 1120
      }
    ],
    "conns": [
      {
        "from": "ln1",
        "to": "sa"
      },
      {
        "from": "sa",
        "to": "a1"
      },
      {
        "from": "a1",
        "to": "ln2"
      },
      {
        "from": "ln2",
        "to": "ca"
      },
      {
        "from": "ca",
        "to": "a2"
      },
      {
        "from": "a2",
        "to": "ln3"
      },
      {
        "from": "ln3",
        "to": "ff"
      },
      {
        "from": "ff",
        "to": "a3"
      }
    ]
  },
  "densenet-block": {
    "name": "DenseNet Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "c1",
        "type": "conv2d",
        "name": "dense_conv_1",
        "params": {
          "outChannels": 32,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "b1",
        "type": "batchNorm",
        "name": "bn_1",
        "params": {},
        "x": 0,
        "y": 140
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "cat1",
        "type": "concatenate",
        "name": "concat_1",
        "params": {
          "dim": 1
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "c2",
        "type": "conv2d",
        "name": "dense_conv_2",
        "params": {
          "outChannels": 32,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "b2",
        "type": "batchNorm",
        "name": "bn_2",
        "params": {},
        "x": 0,
        "y": 700
      },
      {
        "id": "r2",
        "type": "relu",
        "name": "relu_2",
        "params": {},
        "x": 0,
        "y": 840
      },
      {
        "id": "cat2",
        "type": "concatenate",
        "name": "concat_2",
        "params": {
          "dim": 1
        },
        "x": 0,
        "y": 980
      }
    ],
    "conns": [
      {
        "from": "c1",
        "to": "b1"
      },
      {
        "from": "b1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "cat1"
      },
      {
        "from": "c1",
        "to": "cat1"
      },
      {
        "from": "cat1",
        "to": "c2"
      },
      {
        "from": "c2",
        "to": "b2"
      },
      {
        "from": "b2",
        "to": "r2"
      },
      {
        "from": "r2",
        "to": "cat2"
      },
      {
        "from": "cat1",
        "to": "cat2"
      }
    ]
  },
  "tcn-block": {
    "name": "TCN Block",
    "color": "#65a30d",
    "comps": [
      {
        "id": "c1",
        "type": "conv1d",
        "name": "dilated_conv_1",
        "params": {
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 2
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu_1",
        "params": {},
        "x": 0,
        "y": 140
      },
      {
        "id": "d1",
        "type": "dropout",
        "name": "dropout_1",
        "params": {
          "p": 0.2
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "c2",
        "type": "conv1d",
        "name": "dilated_conv_2",
        "params": {
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 4
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "r2",
        "type": "relu",
        "name": "relu_2",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "d2",
        "type": "dropout",
        "name": "dropout_2",
        "params": {
          "p": 0.2
        },
        "x": 0,
        "y": 700
      },
      {
        "id": "res",
        "type": "conv1d",
        "name": "res_conv_1x1",
        "params": {
          "outChannels": 64,
          "kernelSize": 1
        },
        "x": 200,
        "y": 280
      },
      {
        "id": "add",
        "type": "add",
        "name": "add",
        "params": {},
        "x": 0,
        "y": 840
      },
      {
        "id": "out",
        "type": "relu",
        "name": "relu_out",
        "params": {},
        "x": 0,
        "y": 980
      }
    ],
    "conns": [
      {
        "from": "c1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "d1"
      },
      {
        "from": "d1",
        "to": "c2"
      },
      {
        "from": "c2",
        "to": "r2"
      },
      {
        "from": "r2",
        "to": "d2"
      },
      {
        "from": "d2",
        "to": "add"
      },
      {
        "from": "res",
        "to": "add"
      },
      {
        "from": "add",
        "to": "out"
      }
    ]
  },
  "siamese-block": {
    "name": "Siamese Network",
    "color": "#f59e0b",
    "comps": [
      {
        "id": "la_l1",
        "type": "linear",
        "name": "enc_a_fc1",
        "params": {
          "outFeatures": 128,
          "bias": true
        },
        "x": -180,
        "y": 0
      },
      {
        "id": "la_r",
        "type": "relu",
        "name": "enc_a_relu",
        "params": {},
        "x": -180,
        "y": 140
      },
      {
        "id": "la_l2",
        "type": "linear",
        "name": "enc_a_fc2",
        "params": {
          "outFeatures": 64,
          "bias": true
        },
        "x": -180,
        "y": 280
      },
      {
        "id": "lb_l1",
        "type": "linear",
        "name": "enc_b_fc1",
        "params": {
          "outFeatures": 128,
          "bias": true
        },
        "x": 180,
        "y": 0
      },
      {
        "id": "lb_r",
        "type": "relu",
        "name": "enc_b_relu",
        "params": {},
        "x": 180,
        "y": 140
      },
      {
        "id": "lb_l2",
        "type": "linear",
        "name": "enc_b_fc2",
        "params": {
          "outFeatures": 64,
          "bias": true
        },
        "x": 180,
        "y": 280
      },
      {
        "id": "dist",
        "type": "add",
        "name": "distance",
        "params": {},
        "x": 0,
        "y": 490
      },
      {
        "id": "out",
        "type": "output",
        "name": "similarity",
        "params": {},
        "x": 0,
        "y": 630
      }
    ],
    "conns": [
      {
        "from": "la_l1",
        "to": "la_r"
      },
      {
        "from": "la_r",
        "to": "la_l2"
      },
      {
        "from": "la_l2",
        "to": "dist"
      },
      {
        "from": "lb_l1",
        "to": "lb_r"
      },
      {
        "from": "lb_r",
        "to": "lb_l2"
      },
      {
        "from": "lb_l2",
        "to": "dist"
      },
      {
        "from": "dist",
        "to": "out"
      }
    ]
  },
  "graph-readout": {
    "name": "Graph Readout",
    "color": "#3498db",
    "comps": [
      {
        "id": "gcn",
        "type": "graphConv",
        "name": "graph_conv",
        "params": {
          "outFeatures": 128
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "relu",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 140
      },
      {
        "id": "pool",
        "type": "mean",
        "name": "global_pool",
        "params": {
          "dim": 0,
          "keepdim": false
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "lin",
        "type": "linear",
        "name": "classifier",
        "params": {
          "outFeatures": 10,
          "bias": true
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "out",
        "type": "output",
        "name": "output",
        "params": {},
        "x": 0,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "gcn",
        "to": "relu"
      },
      {
        "from": "relu",
        "to": "pool"
      },
      {
        "from": "pool",
        "to": "lin"
      },
      {
        "from": "lin",
        "to": "out"
      }
    ]
  },
  "diffusion-block": {
    "name": "Diffusion Block",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "t_lin",
        "type": "linear",
        "name": "time_proj",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 200,
        "y": 0
      },
      {
        "id": "t_sil",
        "type": "swish",
        "name": "time_silu",
        "params": {},
        "x": 200,
        "y": 140
      },
      {
        "id": "c1",
        "type": "conv2d",
        "name": "conv_1",
        "params": {
          "inChannels": 128,
          "outChannels": 256,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "gn1",
        "type": "groupNorm",
        "name": "gn_1",
        "params": {
          "numGroups": 32,
          "numChannels": 256
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "s1",
        "type": "swish",
        "name": "silu_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "add_t",
        "type": "add",
        "name": "add_time",
        "params": {},
        "x": 0,
        "y": 420
      },
      {
        "id": "c2",
        "type": "conv2d",
        "name": "conv_2",
        "params": {
          "inChannels": 256,
          "outChannels": 256,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "gn2",
        "type": "groupNorm",
        "name": "gn_2",
        "params": {
          "numGroups": 32,
          "numChannels": 256
        },
        "x": 0,
        "y": 700
      },
      {
        "id": "skip",
        "type": "add",
        "name": "skip",
        "params": {},
        "x": 0,
        "y": 840
      }
    ],
    "conns": [
      {
        "from": "t_lin",
        "to": "t_sil"
      },
      {
        "from": "t_sil",
        "to": "add_t"
      },
      {
        "from": "c1",
        "to": "gn1"
      },
      {
        "from": "gn1",
        "to": "s1"
      },
      {
        "from": "s1",
        "to": "add_t"
      },
      {
        "from": "add_t",
        "to": "c2"
      },
      {
        "from": "c2",
        "to": "gn2"
      },
      {
        "from": "gn2",
        "to": "skip"
      },
      {
        "from": "c1",
        "to": "skip"
      }
    ]
  },
  "gan-generator-block": {
    "name": "GAN Generator Block",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "up",
        "type": "transposeConv2d",
        "name": "conv_transpose",
        "params": {
          "inChannels": 256,
          "outChannels": 128,
          "kernelSize": 4,
          "stride": 2,
          "padding": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "bn",
        "type": "batchNorm",
        "name": "bn",
        "params": {
          "numFeatures": 128
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "relu",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "up",
        "to": "bn"
      },
      {
        "from": "bn",
        "to": "relu"
      }
    ]
  },
  "gan-discriminator-block": {
    "name": "GAN Discriminator Block",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "conv",
        "type": "conv2d",
        "name": "conv",
        "params": {
          "inChannels": 128,
          "outChannels": 256,
          "kernelSize": 4,
          "stride": 2,
          "padding": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "in",
        "type": "instanceNorm",
        "name": "inst_norm",
        "params": {
          "numFeatures": 256
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "lrelu",
        "type": "leakyRelu",
        "name": "leaky_relu",
        "params": {
          "negativeSlope": 0.2
        },
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "conv",
        "to": "in"
      },
      {
        "from": "in",
        "to": "lrelu"
      }
    ]
  },
  "dit-block": {
    "name": "DiT Block",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "ada1",
        "type": "adaIN",
        "name": "adaLN_1",
        "params": {
          "numFeatures": 768
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "sa",
        "type": "selfAttention",
        "name": "self_attn",
        "params": {
          "embedDim": 768,
          "numHeads": 12
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "a1",
        "type": "add",
        "name": "add_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "ada2",
        "type": "adaIN",
        "name": "adaLN_2",
        "params": {
          "numFeatures": 768
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "ffn",
        "params": {
          "embedDim": 768,
          "ffDim": 3072
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "a2",
        "type": "add",
        "name": "add_2",
        "params": {},
        "x": 0,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "ada1",
        "to": "sa"
      },
      {
        "from": "sa",
        "to": "a1"
      },
      {
        "from": "a1",
        "to": "ada2"
      },
      {
        "from": "ada2",
        "to": "ff"
      },
      {
        "from": "ff",
        "to": "a2"
      }
    ]
  },
  "vqvae-block": {
    "name": "VQ-VAE Block",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "enc",
        "type": "linear",
        "name": "encoder_proj",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "vb",
        "type": "vaeBottleneck",
        "name": "codebook_quantize",
        "params": {
          "latentDim": 256
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "add",
        "type": "add",
        "name": "straight_through",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "dec",
        "type": "linear",
        "name": "decoder_proj",
        "params": {
          "outFeatures": 512,
          "bias": true
        },
        "x": 0,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "enc",
        "to": "vb"
      },
      {
        "from": "vb",
        "to": "add"
      },
      {
        "from": "enc",
        "to": "add"
      },
      {
        "from": "add",
        "to": "dec"
      }
    ]
  },
  "actor-critic-block": {
    "name": "Actor-Critic Block",
    "color": "#f97316",
    "comps": [
      {
        "id": "enc1",
        "type": "linear",
        "name": "shared_fc1",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 110,
        "y": 0
      },
      {
        "id": "enc2",
        "type": "relu",
        "name": "shared_relu",
        "params": {},
        "x": 110,
        "y": 140
      },
      {
        "id": "act",
        "type": "actorHead",
        "name": "actor_head",
        "params": {
          "actionDim": 4
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "cri",
        "type": "criticHead",
        "name": "critic_head",
        "params": {
          "valueDim": 1
        },
        "x": 220,
        "y": 280
      },
      {
        "id": "po",
        "type": "softmax",
        "name": "policy_out",
        "params": {},
        "x": 0,
        "y": 420
      },
      {
        "id": "vo",
        "type": "linear",
        "name": "value_out",
        "params": {
          "outFeatures": 1,
          "bias": true
        },
        "x": 220,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "enc1",
        "to": "enc2"
      },
      {
        "from": "enc2",
        "to": "act"
      },
      {
        "from": "enc2",
        "to": "cri"
      },
      {
        "from": "act",
        "to": "po"
      },
      {
        "from": "cri",
        "to": "vo"
      }
    ]
  },
  "dqn-block": {
    "name": "DQN Block",
    "color": "#f97316",
    "comps": [
      {
        "id": "cv1",
        "type": "conv2d",
        "name": "conv1",
        "params": {
          "outChannels": 32,
          "kernelSize": 8,
          "stride": 4
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "rl1",
        "type": "relu",
        "name": "relu_1",
        "params": {},
        "x": 0,
        "y": 140
      },
      {
        "id": "cv2",
        "type": "conv2d",
        "name": "conv2",
        "params": {
          "outChannels": 64,
          "kernelSize": 4,
          "stride": 2
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "rl2",
        "type": "relu",
        "name": "relu_2",
        "params": {},
        "x": 0,
        "y": 420
      },
      {
        "id": "flt",
        "type": "flatten",
        "name": "flatten",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "fc",
        "type": "linear",
        "name": "fc_512",
        "params": {
          "outFeatures": 512,
          "bias": true
        },
        "x": 0,
        "y": 700
      },
      {
        "id": "dqn",
        "type": "dqnHead",
        "name": "q_values",
        "params": {
          "actionDim": 18
        },
        "x": 0,
        "y": 840
      }
    ],
    "conns": [
      {
        "from": "cv1",
        "to": "rl1"
      },
      {
        "from": "rl1",
        "to": "cv2"
      },
      {
        "from": "cv2",
        "to": "rl2"
      },
      {
        "from": "rl2",
        "to": "flt"
      },
      {
        "from": "flt",
        "to": "fc"
      },
      {
        "from": "fc",
        "to": "dqn"
      }
    ]
  },
  "clip-block": {
    "name": "CLIP Block",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "ic",
        "type": "conv2d",
        "name": "img_conv",
        "params": {
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "ip",
        "type": "adaptiveAvgPool2d",
        "name": "img_pool",
        "params": {
          "outputSize": [
            1,
            1
          ]
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "if",
        "type": "flatten",
        "name": "img_flatten",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "ipr",
        "type": "projection",
        "name": "img_proj",
        "params": {
          "inFeatures": 64,
          "outFeatures": 512
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "te",
        "type": "embedding",
        "name": "text_embed",
        "params": {
          "vocabSize": 49408,
          "embedDim": 512
        },
        "x": 280,
        "y": 0
      },
      {
        "id": "ta",
        "type": "multiHeadAttention",
        "name": "text_attn",
        "params": {
          "embedDim": 512,
          "numHeads": 8
        },
        "x": 280,
        "y": 140
      },
      {
        "id": "tpr",
        "type": "projection",
        "name": "text_proj",
        "params": {
          "inFeatures": 512,
          "outFeatures": 512
        },
        "x": 280,
        "y": 280
      },
      {
        "id": "fn1",
        "type": "layerNorm",
        "name": "img_norm",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "fn2",
        "type": "layerNorm",
        "name": "text_norm",
        "params": {
          "normalizedShape": 512
        },
        "x": 280,
        "y": 420
      },
      {
        "id": "sim",
        "type": "matmul",
        "name": "similarity",
        "params": {},
        "x": 140,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "ic",
        "to": "ip"
      },
      {
        "from": "ip",
        "to": "if"
      },
      {
        "from": "if",
        "to": "ipr"
      },
      {
        "from": "te",
        "to": "ta"
      },
      {
        "from": "ta",
        "to": "tpr"
      },
      {
        "from": "ipr",
        "to": "fn1"
      },
      {
        "from": "tpr",
        "to": "fn2"
      },
      {
        "from": "fn1",
        "to": "sim"
      },
      {
        "from": "fn2",
        "to": "sim"
      }
    ]
  },
  "cross-modal-fusion": {
    "name": "Cross-Modal Fusion",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "cma",
        "type": "crossModalAttention",
        "name": "cross_modal_attn",
        "params": {
          "embedDim": 512,
          "numHeads": 8
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "fus",
        "type": "fusion",
        "name": "fusion",
        "params": {},
        "x": 0,
        "y": 140
      },
      {
        "id": "prj",
        "type": "projection",
        "name": "projection",
        "params": {
          "inFeatures": 512,
          "outFeatures": 512
        },
        "x": 0,
        "y": 280
      }
    ],
    "conns": [
      {
        "from": "cma",
        "to": "fus"
      },
      {
        "from": "fus",
        "to": "prj"
      }
    ]
  },
  "swin-block": {
    "name": "Swin Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "wa",
        "type": "windowAttention",
        "name": "window_attn",
        "params": {
          "embedDim": 96,
          "numHeads": 3,
          "windowSize": 7
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "a1",
        "type": "add",
        "name": "add_1",
        "params": {},
        "x": 0,
        "y": 140
      },
      {
        "id": "ln1",
        "type": "layerNorm",
        "name": "layer_norm_1",
        "params": {
          "normalizedShape": 96
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "ffn",
        "params": {
          "embedDim": 96,
          "ffDim": 384
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "a2",
        "type": "add",
        "name": "add_2",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "ln2",
        "type": "layerNorm",
        "name": "layer_norm_2",
        "params": {
          "normalizedShape": 96
        },
        "x": 0,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "wa",
        "to": "a1"
      },
      {
        "from": "a1",
        "to": "ln1"
      },
      {
        "from": "ln1",
        "to": "ff"
      },
      {
        "from": "ff",
        "to": "a2"
      },
      {
        "from": "a2",
        "to": "ln2"
      }
    ]
  },
  "wavenet-block": {
    "name": "WaveNet Block",
    "color": "#65a30d",
    "comps": [
      {
        "id": "dc",
        "type": "conv1d",
        "name": "dilated_causal_conv",
        "params": {
          "outChannels": 256,
          "kernelSize": 2,
          "dilation": 2
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "tnh",
        "type": "tanh",
        "name": "gate_tanh",
        "params": {},
        "x": 0,
        "y": 140
      },
      {
        "id": "sig",
        "type": "sigmoid",
        "name": "gate_sigmoid",
        "params": {},
        "x": 220,
        "y": 140
      },
      {
        "id": "gat",
        "type": "multiply",
        "name": "gated_activation",
        "params": {},
        "x": 110,
        "y": 280
      },
      {
        "id": "r1x1",
        "type": "conv1d",
        "name": "res_conv_1x1",
        "params": {
          "outChannels": 256,
          "kernelSize": 1
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "res",
        "type": "add",
        "name": "residual_add",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "s1x1",
        "type": "conv1d",
        "name": "skip_conv_1x1",
        "params": {
          "outChannels": 256,
          "kernelSize": 1
        },
        "x": 220,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "dc",
        "to": "tnh"
      },
      {
        "from": "dc",
        "to": "sig"
      },
      {
        "from": "tnh",
        "to": "gat"
      },
      {
        "from": "sig",
        "to": "gat"
      },
      {
        "from": "gat",
        "to": "r1x1"
      },
      {
        "from": "r1x1",
        "to": "res"
      },
      {
        "from": "gat",
        "to": "s1x1"
      }
    ]
  },
  "stylegan-block": {
    "name": "StyleGAN Block",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "ada",
        "type": "adaIN",
        "name": "style_modulate",
        "params": {
          "numFeatures": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "cv",
        "type": "conv2d",
        "name": "modulated_conv",
        "params": {
          "outChannels": 512,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "noise",
        "type": "add",
        "name": "noise_injection",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "act",
        "type": "leakyRelu",
        "name": "leaky_relu",
        "params": {
          "negativeSlope": 0.2
        },
        "x": 0,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "ada",
        "to": "cv"
      },
      {
        "from": "cv",
        "to": "noise"
      },
      {
        "from": "noise",
        "to": "act"
      }
    ]
  },
  "encoder-decoder": {
    "name": "Encoder-Decoder",
    "color": "#f59e0b",
    "comps": [
      {
        "id": "pe",
        "type": "positionalEncoding",
        "name": "pos_encoding",
        "params": {
          "maxLen": 512,
          "embedDim": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "el1_ln",
        "type": "layerNorm",
        "name": "enc_ln1",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "el1_a",
        "type": "multiHeadAttention",
        "name": "enc_self_attn_1",
        "params": {
          "embedDim": 512,
          "numHeads": 8
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "el1_r",
        "type": "add",
        "name": "enc_add_1",
        "params": {},
        "x": 0,
        "y": 420
      },
      {
        "id": "el1_ff",
        "type": "feedForward",
        "name": "enc_ffn_1",
        "params": {
          "embedDim": 512,
          "ffDim": 2048
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "el1_r2",
        "type": "add",
        "name": "enc_add_2",
        "params": {},
        "x": 0,
        "y": 700
      },
      {
        "id": "dl1_ln",
        "type": "layerNorm",
        "name": "dec_ln1",
        "params": {
          "normalizedShape": 512
        },
        "x": 280,
        "y": 140
      },
      {
        "id": "dl1_ca",
        "type": "causalAttention",
        "name": "dec_causal_attn",
        "params": {
          "embedDim": 512,
          "numHeads": 8
        },
        "x": 280,
        "y": 280
      },
      {
        "id": "dl1_r",
        "type": "add",
        "name": "dec_add_1",
        "params": {},
        "x": 280,
        "y": 420
      },
      {
        "id": "dl1_cx",
        "type": "crossAttention",
        "name": "dec_cross_attn",
        "params": {
          "embedDim": 512,
          "numHeads": 8
        },
        "x": 280,
        "y": 560
      },
      {
        "id": "dl1_r2",
        "type": "add",
        "name": "dec_add_2",
        "params": {},
        "x": 280,
        "y": 700
      },
      {
        "id": "dl1_ff",
        "type": "feedForward",
        "name": "dec_ffn_1",
        "params": {
          "embedDim": 512,
          "ffDim": 2048
        },
        "x": 280,
        "y": 840
      }
    ],
    "conns": [
      {
        "from": "pe",
        "to": "el1_ln"
      },
      {
        "from": "el1_ln",
        "to": "el1_a"
      },
      {
        "from": "el1_a",
        "to": "el1_r"
      },
      {
        "from": "el1_r",
        "to": "el1_ff"
      },
      {
        "from": "el1_ff",
        "to": "el1_r2"
      },
      {
        "from": "dl1_ln",
        "to": "dl1_ca"
      },
      {
        "from": "dl1_ca",
        "to": "dl1_r"
      },
      {
        "from": "dl1_r",
        "to": "dl1_cx"
      },
      {
        "from": "dl1_cx",
        "to": "dl1_r2"
      },
      {
        "from": "dl1_r2",
        "to": "dl1_ff"
      },
      {
        "from": "el1_r2",
        "to": "dl1_cx"
      }
    ]
  },
  "u-net": {
    "name": "U-Net (full)",
    "color": "#f59e0b",
    "comps": [
      {
        "id": "e1c",
        "type": "conv2d",
        "name": "enc1_conv",
        "params": {
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 1
        },
        "x": -240,
        "y": 0
      },
      {
        "id": "e1r",
        "type": "relu",
        "name": "enc1_relu",
        "params": {},
        "x": -240,
        "y": 140
      },
      {
        "id": "e1p",
        "type": "maxpool2d",
        "name": "enc1_pool",
        "params": {
          "kernelSize": 2,
          "stride": 2
        },
        "x": -240,
        "y": 280
      },
      {
        "id": "e2c",
        "type": "conv2d",
        "name": "enc2_conv",
        "params": {
          "outChannels": 128,
          "kernelSize": 3,
          "padding": 1
        },
        "x": -240,
        "y": 420
      },
      {
        "id": "e2r",
        "type": "relu",
        "name": "enc2_relu",
        "params": {},
        "x": -240,
        "y": 560
      },
      {
        "id": "e2p",
        "type": "maxpool2d",
        "name": "enc2_pool",
        "params": {
          "kernelSize": 2,
          "stride": 2
        },
        "x": -240,
        "y": 700
      },
      {
        "id": "bn",
        "type": "conv2d",
        "name": "bottleneck",
        "params": {
          "outChannels": 256,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "bnr",
        "type": "relu",
        "name": "bottleneck_relu",
        "params": {},
        "x": 0,
        "y": 980
      },
      {
        "id": "d2u",
        "type": "transposeConv2d",
        "name": "dec2_up",
        "params": {
          "outChannels": 128,
          "kernelSize": 2,
          "stride": 2
        },
        "x": 240,
        "y": 1120
      },
      {
        "id": "d2cat",
        "type": "concatenate",
        "name": "dec2_concat",
        "params": {
          "dim": 1
        },
        "x": 240,
        "y": 1260
      },
      {
        "id": "d2c",
        "type": "conv2d",
        "name": "dec2_conv",
        "params": {
          "outChannels": 128,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 240,
        "y": 1400
      },
      {
        "id": "d1u",
        "type": "transposeConv2d",
        "name": "dec1_up",
        "params": {
          "outChannels": 64,
          "kernelSize": 2,
          "stride": 2
        },
        "x": 240,
        "y": 1540
      },
      {
        "id": "d1cat",
        "type": "concatenate",
        "name": "dec1_concat",
        "params": {
          "dim": 1
        },
        "x": 240,
        "y": 1680
      }
    ],
    "conns": [
      {
        "from": "e1c",
        "to": "e1r"
      },
      {
        "from": "e1r",
        "to": "e1p"
      },
      {
        "from": "e1p",
        "to": "e2c"
      },
      {
        "from": "e2c",
        "to": "e2r"
      },
      {
        "from": "e2r",
        "to": "e2p"
      },
      {
        "from": "e2p",
        "to": "bn"
      },
      {
        "from": "bn",
        "to": "bnr"
      },
      {
        "from": "bnr",
        "to": "d2u"
      },
      {
        "from": "d2u",
        "to": "d2cat"
      },
      {
        "from": "e2r",
        "to": "d2cat"
      },
      {
        "from": "d2cat",
        "to": "d2c"
      },
      {
        "from": "d2c",
        "to": "d1u"
      },
      {
        "from": "d1u",
        "to": "d1cat"
      },
      {
        "from": "e1r",
        "to": "d1cat"
      }
    ]
  },
  "vae-decoder": {
    "name": "VAE Decoder",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "in",
        "type": "linear",
        "name": "latent_proj",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "r",
        "type": "relu",
        "name": "dec_relu",
        "params": {},
        "x": 0,
        "y": 140
      },
      {
        "id": "h",
        "type": "linear",
        "name": "dec_hidden",
        "params": {
          "outFeatures": 512,
          "bias": true
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "out",
        "type": "sigmoid",
        "name": "reconstruction",
        "params": {},
        "x": 0,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "in",
        "to": "r"
      },
      {
        "from": "r",
        "to": "h"
      },
      {
        "from": "h",
        "to": "out"
      }
    ]
  },
  "graphsage-block": {
    "name": "GraphSAGE Block",
    "color": "#3498db",
    "comps": [
      {
        "id": "sage",
        "type": "graphSAGE",
        "name": "sage_aggregate",
        "params": {
          "outFeatures": 128,
          "aggregator": "mean"
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "bn",
        "type": "batchNorm",
        "name": "batch_norm",
        "params": {
          "numFeatures": 128
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "r",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "do",
        "type": "dropout",
        "name": "dropout",
        "params": {
          "p": 0.2
        },
        "x": 0,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "sage",
        "to": "bn"
      },
      {
        "from": "bn",
        "to": "r"
      },
      {
        "from": "r",
        "to": "do"
      }
    ]
  },
  "gin-block": {
    "name": "GIN Block",
    "color": "#3498db",
    "comps": [
      {
        "id": "gin",
        "type": "gin",
        "name": "gin_aggregate",
        "params": {
          "outFeatures": 128
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "fc",
        "type": "linear",
        "name": "mlp_fc",
        "params": {
          "outFeatures": 128,
          "bias": true
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "bn",
        "type": "batchNorm",
        "name": "batch_norm",
        "params": {
          "numFeatures": 128
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "r",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 420
      },
      {
        "id": "do",
        "type": "dropout",
        "name": "dropout",
        "params": {
          "p": 0.2
        },
        "x": 0,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "gin",
        "to": "fc"
      },
      {
        "from": "fc",
        "to": "bn"
      },
      {
        "from": "bn",
        "to": "r"
      },
      {
        "from": "r",
        "to": "do"
      }
    ]
  },
  "adapter-block": {
    "name": "Adapter Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "down",
        "type": "linear",
        "name": "down_project",
        "params": {
          "outFeatures": 64,
          "bias": true
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "r",
        "type": "relu",
        "name": "adapter_relu",
        "params": {},
        "x": 0,
        "y": 140
      },
      {
        "id": "up",
        "type": "linear",
        "name": "up_project",
        "params": {
          "outFeatures": 768,
          "bias": true
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "down",
        "to": "r"
      },
      {
        "from": "r",
        "to": "up"
      },
      {
        "from": "up",
        "to": "add"
      }
    ]
  },
  "aspp-block": {
    "name": "ASPP Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "b1",
        "type": "conv2d",
        "name": "aspp_1x1",
        "params": {
          "outChannels": 256,
          "kernelSize": 1
        },
        "x": -240,
        "y": 0
      },
      {
        "id": "b2",
        "type": "dilatedConv2d",
        "name": "aspp_d6",
        "params": {
          "outChannels": 256,
          "kernelSize": 3,
          "padding": 6,
          "dilation": 6
        },
        "x": -80,
        "y": 0
      },
      {
        "id": "b3",
        "type": "dilatedConv2d",
        "name": "aspp_d12",
        "params": {
          "outChannels": 256,
          "kernelSize": 3,
          "padding": 12,
          "dilation": 12
        },
        "x": 80,
        "y": 0
      },
      {
        "id": "b4",
        "type": "dilatedConv2d",
        "name": "aspp_d18",
        "params": {
          "outChannels": 256,
          "kernelSize": 3,
          "padding": 18,
          "dilation": 18
        },
        "x": 240,
        "y": 0
      },
      {
        "id": "cat",
        "type": "concatenate",
        "name": "concat",
        "params": {
          "dim": 1
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "out",
        "type": "conv2d",
        "name": "project_1x1",
        "params": {
          "outChannels": 256,
          "kernelSize": 1
        },
        "x": 0,
        "y": 420
      }
    ],
    "conns": [
      {
        "from": "b1",
        "to": "cat"
      },
      {
        "from": "b2",
        "to": "cat"
      },
      {
        "from": "b3",
        "to": "cat"
      },
      {
        "from": "b4",
        "to": "cat"
      },
      {
        "from": "cat",
        "to": "out"
      }
    ]
  },
  "rwkv-block": {
    "name": "RWKV Block",
    "color": "#65a30d",
    "comps": [
      {
        "id": "ln1",
        "type": "layerNorm",
        "name": "ln_time",
        "params": {
          "normalizedShape": 1024
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "tm",
        "type": "linear",
        "name": "time_mix",
        "params": {
          "outFeatures": 1024,
          "bias": true
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "a1",
        "type": "add",
        "name": "add_time",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "ln2",
        "type": "layerNorm",
        "name": "ln_channel",
        "params": {
          "normalizedShape": 1024
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "cm",
        "type": "feedForward",
        "name": "channel_mix",
        "params": {
          "embedDim": 1024,
          "ffDim": 4096
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "a2",
        "type": "add",
        "name": "add_channel",
        "params": {},
        "x": 0,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "ln1",
        "to": "tm"
      },
      {
        "from": "tm",
        "to": "a1"
      },
      {
        "from": "a1",
        "to": "ln2"
      },
      {
        "from": "ln2",
        "to": "cm"
      },
      {
        "from": "cm",
        "to": "a2"
      }
    ]
  },
  "ppo-block": {
    "name": "PPO Block",
    "color": "#f97316",
    "comps": [
      {
        "id": "enc1",
        "type": "linear",
        "name": "shared_fc1",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 110,
        "y": 0
      },
      {
        "id": "enc2",
        "type": "tanh",
        "name": "shared_tanh",
        "params": {},
        "x": 110,
        "y": 140
      },
      {
        "id": "enc3",
        "type": "linear",
        "name": "shared_fc2",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 110,
        "y": 280
      },
      {
        "id": "act",
        "type": "actorHead",
        "name": "policy_head",
        "params": {
          "actionDim": 6
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "cri",
        "type": "criticHead",
        "name": "value_head",
        "params": {
          "valueDim": 1
        },
        "x": 220,
        "y": 420
      },
      {
        "id": "po",
        "type": "softmax",
        "name": "clipped_policy",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "vo",
        "type": "linear",
        "name": "value_out",
        "params": {
          "outFeatures": 1,
          "bias": true
        },
        "x": 220,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "enc1",
        "to": "enc2"
      },
      {
        "from": "enc2",
        "to": "enc3"
      },
      {
        "from": "enc3",
        "to": "act"
      },
      {
        "from": "enc3",
        "to": "cri"
      },
      {
        "from": "act",
        "to": "po"
      },
      {
        "from": "cri",
        "to": "vo"
      }
    ]
  },
  "shufflenet-block": {
    "name": "ShuffleNet Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "gc1",
        "type": "conv2d",
        "name": "group_conv_1x1",
        "params": {
          "outChannels": 64,
          "kernelSize": 1,
          "groups": 4
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "bn1",
        "type": "batchNorm",
        "name": "bn_1",
        "params": {
          "numFeatures": 64
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "cs",
        "type": "channelShuffle",
        "name": "channel_shuffle",
        "params": {
          "groups": 4
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "dw",
        "type": "depthwiseConv2d",
        "name": "depthwise_3x3",
        "params": {
          "kernelSize": 3,
          "padding": 1,
          "stride": 1
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "bn2",
        "type": "batchNorm",
        "name": "bn_2",
        "params": {
          "numFeatures": 64
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "gc2",
        "type": "conv2d",
        "name": "group_conv_proj",
        "params": {
          "outChannels": 64,
          "kernelSize": 1,
          "groups": 4
        },
        "x": 0,
        "y": 700
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 840
      }
    ],
    "conns": [
      {
        "from": "gc1",
        "to": "bn1"
      },
      {
        "from": "bn1",
        "to": "cs"
      },
      {
        "from": "cs",
        "to": "dw"
      },
      {
        "from": "dw",
        "to": "bn2"
      },
      {
        "from": "bn2",
        "to": "gc2"
      },
      {
        "from": "gc2",
        "to": "add"
      },
      {
        "from": "gc1",
        "to": "add"
      }
    ]
  },
  "res2net-block": {
    "name": "Res2Net Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "pre",
        "type": "conv2d",
        "name": "pre_1x1",
        "params": {
          "outChannels": 256,
          "kernelSize": 1
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "sp",
        "type": "split",
        "name": "split_4",
        "params": {
          "dim": 1,
          "splits": 4
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "b2",
        "type": "conv2d",
        "name": "conv_3x3_2",
        "params": {
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 1
        },
        "x": -60,
        "y": 280
      },
      {
        "id": "b3",
        "type": "conv2d",
        "name": "conv_3x3_3",
        "params": {
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 60,
        "y": 280
      },
      {
        "id": "b4",
        "type": "conv2d",
        "name": "conv_3x3_4",
        "params": {
          "outChannels": 64,
          "kernelSize": 3,
          "padding": 1
        },
        "x": 180,
        "y": 280
      },
      {
        "id": "cat",
        "type": "concatenate",
        "name": "concat",
        "params": {
          "dim": 1
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "post",
        "type": "conv2d",
        "name": "post_1x1",
        "params": {
          "outChannels": 256,
          "kernelSize": 1
        },
        "x": 0,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "pre",
        "to": "sp"
      },
      {
        "from": "sp",
        "to": "b2"
      },
      {
        "from": "sp",
        "to": "b3"
      },
      {
        "from": "sp",
        "to": "b4"
      },
      {
        "from": "sp",
        "to": "cat"
      },
      {
        "from": "b2",
        "to": "cat"
      },
      {
        "from": "b3",
        "to": "cat"
      },
      {
        "from": "b4",
        "to": "cat"
      },
      {
        "from": "cat",
        "to": "post"
      }
    ]
  },
  "perceiver-block": {
    "name": "Perceiver Block",
    "color": "#9b59b6",
    "comps": [
      {
        "id": "lat",
        "type": "embedding",
        "name": "latent_array",
        "params": {
          "numEmbeddings": 256,
          "embeddingDim": 512
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "ca",
        "type": "crossAttention",
        "name": "cross_attn",
        "params": {
          "embedDim": 512,
          "numHeads": 8
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "a1",
        "type": "add",
        "name": "add_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "sa",
        "type": "multiHeadAttention",
        "name": "self_attn",
        "params": {
          "embedDim": 512,
          "numHeads": 8
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "a2",
        "type": "add",
        "name": "add_2",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "ffn",
        "params": {
          "embedDim": 512,
          "ffDim": 2048
        },
        "x": 0,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "lat",
        "to": "ca"
      },
      {
        "from": "ca",
        "to": "a1"
      },
      {
        "from": "a1",
        "to": "sa"
      },
      {
        "from": "sa",
        "to": "a2"
      },
      {
        "from": "a2",
        "to": "ff"
      }
    ]
  },
  "s4-block": {
    "name": "S4 Block",
    "color": "#65a30d",
    "comps": [
      {
        "id": "in",
        "type": "linear",
        "name": "s4_linear_in",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "ssm",
        "type": "mamba",
        "name": "s4_kernel",
        "params": {
          "dModel": 256,
          "dState": 64
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "glu",
        "type": "glu",
        "name": "s4_gate",
        "params": {
          "dim": -1
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "out",
        "type": "linear",
        "name": "s4_linear_out",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "add",
        "type": "add",
        "name": "residual",
        "params": {},
        "x": 0,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "in",
        "to": "ssm"
      },
      {
        "from": "ssm",
        "to": "glu"
      },
      {
        "from": "glu",
        "to": "out"
      },
      {
        "from": "out",
        "to": "add"
      },
      {
        "from": "in",
        "to": "add"
      }
    ]
  },
  "flow-block": {
    "name": "Normalizing Flow Block",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "sp",
        "type": "split",
        "name": "split_half",
        "params": {
          "dim": 1,
          "splits": 2
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "fc1",
        "type": "linear",
        "name": "mlp_fc1",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 200,
        "y": 140
      },
      {
        "id": "r",
        "type": "relu",
        "name": "mlp_relu",
        "params": {},
        "x": 200,
        "y": 280
      },
      {
        "id": "fc2",
        "type": "linear",
        "name": "scale_shift",
        "params": {
          "outFeatures": 128,
          "bias": true
        },
        "x": 200,
        "y": 420
      },
      {
        "id": "aff",
        "type": "multiply",
        "name": "affine",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "cat",
        "type": "concatenate",
        "name": "concat_halves",
        "params": {
          "dim": 1
        },
        "x": 0,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "sp",
        "to": "fc1"
      },
      {
        "from": "fc1",
        "to": "r"
      },
      {
        "from": "r",
        "to": "fc2"
      },
      {
        "from": "sp",
        "to": "aff"
      },
      {
        "from": "fc2",
        "to": "aff"
      },
      {
        "from": "sp",
        "to": "cat"
      },
      {
        "from": "aff",
        "to": "cat"
      }
    ]
  },
  "q-former-block": {
    "name": "Q-Former Block",
    "color": "#7c5cff",
    "comps": [
      {
        "id": "q",
        "type": "embedding",
        "name": "query_tokens",
        "params": {
          "numEmbeddings": 32,
          "embeddingDim": 768
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "ca",
        "type": "crossAttention",
        "name": "image_attn",
        "params": {
          "embedDim": 768,
          "numHeads": 12
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "a1",
        "type": "add",
        "name": "add_1",
        "params": {},
        "x": 0,
        "y": 280
      },
      {
        "id": "sa",
        "type": "multiHeadAttention",
        "name": "query_self_attn",
        "params": {
          "embedDim": 768,
          "numHeads": 12
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "ffn",
        "params": {
          "embedDim": 768,
          "ffDim": 3072
        },
        "x": 0,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "q",
        "to": "ca"
      },
      {
        "from": "ca",
        "to": "a1"
      },
      {
        "from": "a1",
        "to": "sa"
      },
      {
        "from": "sa",
        "to": "ff"
      }
    ]
  },
  "graph-transformer-block": {
    "name": "Graph Transformer Block",
    "color": "#3498db",
    "comps": [
      {
        "id": "pe",
        "type": "positionalEncoding",
        "name": "laplacian_pe",
        "params": {
          "maxLen": 256,
          "embedDim": 256
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "ln1",
        "type": "layerNorm",
        "name": "ln_1",
        "params": {
          "normalizedShape": 256
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "sa",
        "type": "multiHeadAttention",
        "name": "global_attn",
        "params": {
          "embedDim": 256,
          "numHeads": 8
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "a1",
        "type": "add",
        "name": "add_1",
        "params": {},
        "x": 0,
        "y": 420
      },
      {
        "id": "ln2",
        "type": "layerNorm",
        "name": "ln_2",
        "params": {
          "normalizedShape": 256
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "ffn",
        "params": {
          "embedDim": 256,
          "ffDim": 1024
        },
        "x": 0,
        "y": 700
      }
    ],
    "conns": [
      {
        "from": "pe",
        "to": "ln1"
      },
      {
        "from": "ln1",
        "to": "sa"
      },
      {
        "from": "sa",
        "to": "a1"
      },
      {
        "from": "a1",
        "to": "ln2"
      },
      {
        "from": "ln2",
        "to": "ff"
      }
    ]
  },
  "bert-encoder-stack": {
    "name": "BERT Encoder Stack",
    "color": "#f59e0b",
    "comps": [
      {
        "id": "emb",
        "type": "embedding",
        "name": "token_embed",
        "params": {
          "numEmbeddings": 30522,
          "embeddingDim": 768
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "lpe",
        "type": "learnedPositionalEmbedding",
        "name": "pos_embed",
        "params": {
          "maxLen": 512,
          "embedDim": 768
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "t0_ln",
        "type": "layerNorm",
        "name": "enc1_ln1",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "t0_mha",
        "type": "multiHeadAttention",
        "name": "enc1_attn",
        "params": {
          "embedDim": 768,
          "numHeads": 12
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "t0_a1",
        "type": "add",
        "name": "enc1_add1",
        "params": {},
        "x": 0,
        "y": 560
      },
      {
        "id": "t0_ln2",
        "type": "layerNorm",
        "name": "enc1_ln2",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 700
      },
      {
        "id": "t0_ff",
        "type": "feedForward",
        "name": "enc1_ffn",
        "params": {
          "embedDim": 768,
          "ffDim": 3072
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "t0_a2",
        "type": "add",
        "name": "enc1_add2",
        "params": {},
        "x": 0,
        "y": 980
      },
      {
        "id": "t1_ln",
        "type": "layerNorm",
        "name": "enc2_ln1",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 1120
      },
      {
        "id": "t1_mha",
        "type": "multiHeadAttention",
        "name": "enc2_attn",
        "params": {
          "embedDim": 768,
          "numHeads": 12
        },
        "x": 0,
        "y": 1260
      },
      {
        "id": "t1_a1",
        "type": "add",
        "name": "enc2_add1",
        "params": {},
        "x": 0,
        "y": 1400
      },
      {
        "id": "t1_ln2",
        "type": "layerNorm",
        "name": "enc2_ln2",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 1540
      },
      {
        "id": "t1_ff",
        "type": "feedForward",
        "name": "enc2_ffn",
        "params": {
          "embedDim": 768,
          "ffDim": 3072
        },
        "x": 0,
        "y": 1680
      },
      {
        "id": "t1_a2",
        "type": "add",
        "name": "enc2_add2",
        "params": {},
        "x": 0,
        "y": 1820
      },
      {
        "id": "t2_ln",
        "type": "layerNorm",
        "name": "enc3_ln1",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 1960
      },
      {
        "id": "t2_mha",
        "type": "multiHeadAttention",
        "name": "enc3_attn",
        "params": {
          "embedDim": 768,
          "numHeads": 12
        },
        "x": 0,
        "y": 2100
      },
      {
        "id": "t2_a1",
        "type": "add",
        "name": "enc3_add1",
        "params": {},
        "x": 0,
        "y": 2240
      },
      {
        "id": "t2_ln2",
        "type": "layerNorm",
        "name": "enc3_ln2",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 2380
      },
      {
        "id": "t2_ff",
        "type": "feedForward",
        "name": "enc3_ffn",
        "params": {
          "embedDim": 768,
          "ffDim": 3072
        },
        "x": 0,
        "y": 2520
      },
      {
        "id": "t2_a2",
        "type": "add",
        "name": "enc3_add2",
        "params": {},
        "x": 0,
        "y": 2660
      },
      {
        "id": "t3_ln",
        "type": "layerNorm",
        "name": "enc4_ln1",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 2800
      },
      {
        "id": "t3_mha",
        "type": "multiHeadAttention",
        "name": "enc4_attn",
        "params": {
          "embedDim": 768,
          "numHeads": 12
        },
        "x": 0,
        "y": 2940
      },
      {
        "id": "t3_a1",
        "type": "add",
        "name": "enc4_add1",
        "params": {},
        "x": 0,
        "y": 3080
      },
      {
        "id": "t3_ln2",
        "type": "layerNorm",
        "name": "enc4_ln2",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 3220
      },
      {
        "id": "t3_ff",
        "type": "feedForward",
        "name": "enc4_ffn",
        "params": {
          "embedDim": 768,
          "ffDim": 3072
        },
        "x": 0,
        "y": 3360
      },
      {
        "id": "t3_a2",
        "type": "add",
        "name": "enc4_add2",
        "params": {},
        "x": 0,
        "y": 3500
      }
    ],
    "conns": [
      {
        "from": "emb",
        "to": "lpe"
      },
      {
        "from": "lpe",
        "to": "t0_ln"
      },
      {
        "from": "t0_ln",
        "to": "t0_mha"
      },
      {
        "from": "t0_mha",
        "to": "t0_a1"
      },
      {
        "from": "t0_a1",
        "to": "t0_ln2"
      },
      {
        "from": "t0_ln2",
        "to": "t0_ff"
      },
      {
        "from": "t0_ff",
        "to": "t0_a2"
      },
      {
        "from": "t0_a2",
        "to": "t1_ln"
      },
      {
        "from": "t1_ln",
        "to": "t1_mha"
      },
      {
        "from": "t1_mha",
        "to": "t1_a1"
      },
      {
        "from": "t1_a1",
        "to": "t1_ln2"
      },
      {
        "from": "t1_ln2",
        "to": "t1_ff"
      },
      {
        "from": "t1_ff",
        "to": "t1_a2"
      },
      {
        "from": "t1_a2",
        "to": "t2_ln"
      },
      {
        "from": "t2_ln",
        "to": "t2_mha"
      },
      {
        "from": "t2_mha",
        "to": "t2_a1"
      },
      {
        "from": "t2_a1",
        "to": "t2_ln2"
      },
      {
        "from": "t2_ln2",
        "to": "t2_ff"
      },
      {
        "from": "t2_ff",
        "to": "t2_a2"
      },
      {
        "from": "t2_a2",
        "to": "t3_ln"
      },
      {
        "from": "t3_ln",
        "to": "t3_mha"
      },
      {
        "from": "t3_mha",
        "to": "t3_a1"
      },
      {
        "from": "t3_a1",
        "to": "t3_ln2"
      },
      {
        "from": "t3_ln2",
        "to": "t3_ff"
      },
      {
        "from": "t3_ff",
        "to": "t3_a2"
      }
    ]
  },
  "patchtst-block": {
    "name": "PatchTST Encoder",
    "color": "#65a30d",
    "comps": [
      {
        "id": "inp",
        "type": "input",
        "name": "input",
        "params": {
          "shape": [
            7,
            512
          ]
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "rin",
        "type": "revIN",
        "name": "revin",
        "params": {
          "numFeatures": 7,
          "eps": 0.00001,
          "affine": true
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "pe",
        "type": "patchEmbed",
        "name": "patch_embed",
        "params": {
          "patchSize": 16,
          "embedDim": 128
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "tb1",
        "type": "transformerBlock",
        "name": "encoder_1",
        "params": {
          "embedDim": 128,
          "numHeads": 8,
          "ffDim": 256
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "tb2",
        "type": "transformerBlock",
        "name": "encoder_2",
        "params": {
          "embedDim": 128,
          "numHeads": 8,
          "ffDim": 256
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "ln",
        "type": "layerNorm",
        "name": "norm",
        "params": {
          "normalizedShape": 128
        },
        "x": 0,
        "y": 700
      },
      {
        "id": "head",
        "type": "linear",
        "name": "forecast_head",
        "params": {
          "outFeatures": 96,
          "bias": true
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "out",
        "type": "output",
        "name": "output",
        "params": {},
        "x": 0,
        "y": 980
      }
    ],
    "conns": [
      {
        "from": "inp",
        "to": "rin"
      },
      {
        "from": "rin",
        "to": "pe"
      },
      {
        "from": "pe",
        "to": "tb1"
      },
      {
        "from": "tb1",
        "to": "tb2"
      },
      {
        "from": "tb2",
        "to": "ln"
      },
      {
        "from": "ln",
        "to": "head"
      },
      {
        "from": "head",
        "to": "out"
      }
    ]
  },
  "itransformer-block": {
    "name": "iTransformer Block",
    "color": "#65a30d",
    "comps": [
      {
        "id": "inp",
        "type": "input",
        "name": "input",
        "params": {
          "shape": [
            7,
            96
          ]
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "emb",
        "type": "linear",
        "name": "variate_embed",
        "params": {
          "outFeatures": 512,
          "bias": true
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "mha",
        "type": "multiHeadAttention",
        "name": "variate_attn",
        "params": {
          "embedDim": 512,
          "numHeads": 8,
          "dropout": 0.1
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "ln",
        "type": "layerNorm",
        "name": "norm",
        "params": {
          "normalizedShape": 512
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "ffn",
        "params": {
          "dModel": 512,
          "dff": 2048,
          "dropout": 0.1
        },
        "x": 0,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "inp",
        "to": "emb"
      },
      {
        "from": "emb",
        "to": "mha"
      },
      {
        "from": "mha",
        "to": "ln"
      },
      {
        "from": "ln",
        "to": "ff"
      }
    ]
  },
  "pointnet-sa-block": {
    "name": "PointNet++ SA Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "inp",
        "type": "input",
        "name": "points",
        "params": {
          "shape": [
            1024,
            3
          ]
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "sa",
        "type": "setAbstraction",
        "name": "set_abstraction",
        "params": {
          "numPoints": 512,
          "radius": 0.2,
          "numSamples": 32,
          "mlp": [
            64,
            64,
            128
          ]
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "l1",
        "type": "linear",
        "name": "shared_mlp_1",
        "params": {
          "outFeatures": 128,
          "bias": true
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "r1",
        "type": "relu",
        "name": "relu",
        "params": {},
        "x": 0,
        "y": 420
      },
      {
        "id": "l2",
        "type": "linear",
        "name": "shared_mlp_2",
        "params": {
          "outFeatures": 256,
          "bias": true
        },
        "x": 0,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "inp",
        "to": "sa"
      },
      {
        "from": "sa",
        "to": "l1"
      },
      {
        "from": "l1",
        "to": "r1"
      },
      {
        "from": "r1",
        "to": "l2"
      }
    ]
  },
  "timesformer-block": {
    "name": "TimeSformer Block",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "tub",
        "type": "tubeletEmbed",
        "name": "tubelet_embed",
        "params": {
          "tubeletSize": [
            2,
            16,
            16
          ],
          "embedDim": 768
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "dst",
        "type": "dividedSpaceTimeAttention",
        "name": "space_time_attn",
        "params": {
          "embedDim": 768,
          "numHeads": 12
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "ln1",
        "type": "layerNorm",
        "name": "norm_1",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "ff",
        "type": "feedForward",
        "name": "ffn",
        "params": {
          "embedDim": 768,
          "ffDim": 3072
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "ln2",
        "type": "layerNorm",
        "name": "norm_2",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 560
      }
    ],
    "conns": [
      {
        "from": "tub",
        "to": "dst"
      },
      {
        "from": "dst",
        "to": "ln1"
      },
      {
        "from": "ln1",
        "to": "ff"
      },
      {
        "from": "ff",
        "to": "ln2"
      }
    ]
  },
  "vivit-block": {
    "name": "ViViT Factorized Encoder",
    "color": "#14b8a6",
    "comps": [
      {
        "id": "inp",
        "type": "input",
        "name": "video",
        "params": {
          "shape": [
            3,
            32,
            224,
            224
          ]
        },
        "x": 0,
        "y": 0
      },
      {
        "id": "tub",
        "type": "tubeletEmbed",
        "name": "tubelet_embed",
        "params": {
          "tubeletSize": [
            2,
            16,
            16
          ],
          "embedDim": 768
        },
        "x": 0,
        "y": 140
      },
      {
        "id": "sp",
        "type": "transformerBlock",
        "name": "spatial_encoder",
        "params": {
          "embedDim": 768,
          "numHeads": 12,
          "ffDim": 3072
        },
        "x": 0,
        "y": 280
      },
      {
        "id": "ls",
        "type": "layerNorm",
        "name": "spatial_norm",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 420
      },
      {
        "id": "tp",
        "type": "transformerBlock",
        "name": "temporal_encoder",
        "params": {
          "embedDim": 768,
          "numHeads": 12,
          "ffDim": 3072
        },
        "x": 0,
        "y": 560
      },
      {
        "id": "lt",
        "type": "layerNorm",
        "name": "temporal_norm",
        "params": {
          "normalizedShape": 768
        },
        "x": 0,
        "y": 700
      },
      {
        "id": "head",
        "type": "linear",
        "name": "classifier",
        "params": {
          "outFeatures": 400,
          "bias": true
        },
        "x": 0,
        "y": 840
      },
      {
        "id": "out",
        "type": "output",
        "name": "output",
        "params": {},
        "x": 0,
        "y": 980
      }
    ],
    "conns": [
      {
        "from": "inp",
        "to": "tub"
      },
      {
        "from": "tub",
        "to": "sp"
      },
      {
        "from": "sp",
        "to": "ls"
      },
      {
        "from": "ls",
        "to": "tp"
      },
      {
        "from": "tp",
        "to": "lt"
      },
      {
        "from": "lt",
        "to": "head"
      },
      {
        "from": "head",
        "to": "out"
      }
    ]
  }
};
