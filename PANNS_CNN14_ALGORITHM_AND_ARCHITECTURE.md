# PANNs CNN14: Model and Architecture

## 1. What PANNs is

**PANNs** means **Pretrained Audio Neural Networks**. It is a family of deep
learning models for understanding audio. This project uses **CNN14**, a
convolutional neural network pretrained for general sound-event recognition.

The pretrained CNN14 checkpoint was trained on **AudioSet**, a large audio
event dataset with 527 sound labels. Its learned filters can represent acoustic
patterns such as impacts, machinery, animals, speech, and environmental
ambience.

In this project, the pretrained CNN14 is used as a **frozen feature extractor**:
its learned weights are loaded and used to convert a recording into a numeric
audio representation. The AudioSet classifier output is not used as the
project's final ESC-50 prediction.

## 2. PANNs CNN14 architecture

```text
Mono waveform
32 kHz, 5 seconds (160,000 samples)
        |
        v
Short-Time Fourier Transform (STFT)
Hann window, 1,024-sample window, 320-sample hop
        |
        v
Log-mel filter bank
64 mel bands, 50 Hz to 14,000 Hz
        |
        v
Batch normalization
        |
        v
CNN block 1: 2 x 3x3 convolutions -> 64 channels -> average pool
        |
CNN block 2: 2 x 3x3 convolutions -> 128 channels -> average pool
        |
CNN block 3: 2 x 3x3 convolutions -> 256 channels -> average pool
        |
CNN block 4: 2 x 3x3 convolutions -> 512 channels -> average pool
        |
CNN block 5: 2 x 3x3 convolutions -> 1,024 channels -> average pool
        |
CNN block 6: 2 x 3x3 convolutions -> 2,048 channels
        |
        v
Frequency averaging and temporal max/mean pooling
        |
        v
Fully connected layer: 2,048 -> 2,048, ReLU
        |
        +--------------------------+
        |                          |
        v                          v
2,048-value audio embedding   AudioSet output layer
                              2,048 -> 527, sigmoid
```

### Convolution block structure

Each CNN block contains two 2D convolution layers. Each convolution uses a
3 x 3 kernel and is followed by batch normalization and a ReLU activation.
Average pooling reduces the time and frequency dimensions after each of the
first five blocks. The sixth block uses a 1 x 1 pooling operation.

| Block | Input channels | Output channels | Layers in the block |
|---|---:|---:|---|
| 1 | 1 | 64 | Two 3 x 3 Conv2D + batch normalization + ReLU |
| 2 | 64 | 128 | Two 3 x 3 Conv2D + batch normalization + ReLU |
| 3 | 128 | 256 | Two 3 x 3 Conv2D + batch normalization + ReLU |
| 4 | 256 | 512 | Two 3 x 3 Conv2D + batch normalization + ReLU |
| 5 | 512 | 1,024 | Two 3 x 3 Conv2D + batch normalization + ReLU |
| 6 | 1,024 | 2,048 | Two 3 x 3 Conv2D + batch normalization + ReLU |

CNN14 therefore has **12 convolution layers** in its six blocks. The name
CNN14 refers to the convolutional network together with its two fully connected
layers: the 2,048-unit feature layer and the original AudioSet output layer.

Dropout layers are present in the network and are active during training. In
inference mode, dropout is disabled.

## 3. Audio input used in this project

PANNs CNN14 expects a waveform sampled at **32,000 Hz**. The project prepares
each clip as follows:

1. Read the audio and convert it to mono.
2. Resample it to 32 kHz.
3. Make the model input five seconds long: pad shorter clips with zeros and
   truncate longer clips.
4. Pass the waveform to the PANNs model.

A five-second mono waveform at 32 kHz contains:

```text
32,000 samples/second x 5 seconds = 160,000 samples
```

PANNs creates its STFT and log-mel representation internally. The 16 kHz
log-mel spectrogram used by the earlier CNN in this project is not the input
format for PANNs.

## 4. PANNs output used by the project

CNN14 produces two relevant outputs:

1. **Audio embedding:** a 2,048-dimensional vector representing the input
   recording. The project uses this vector as the learned representation of
   the sound.
2. **AudioSet class scores:** 527 sigmoid scores for the original AudioSet
   labels. These scores are not used as the project's ESC-50 class outputs.

The project obtains the embedding from the PANNs inference interface. This
document focuses on the PANNs model and its outputs; downstream ESC-50
classification is outside its scope.

## 5. Frozen feature extraction versus fine-tuning

There are two common ways to adapt a pretrained network:

- **Frozen feature extraction:** keep the pretrained CNN weights fixed and use
  its embedding as a representation of the input audio.
- **Fine-tuning:** continue training some or all of the CNN weights using
  examples from the target dataset.

This project uses the **frozen feature extraction** approach. It loads the
pretrained PANNs weights and runs CNN14 in evaluation mode to obtain embeddings.
It does **not** fine-tune CNN14 on ESC-50.

## 6. Checkpoint and implementation

- Model family: PANNs CNN14
- Pretraining task: AudioSet sound-event recognition
- Checkpoint used by this project: `Cnn14_mAP=0.431.pth`
- Sample rate: 32,000 Hz
- FFT window: 1,024 samples
- STFT hop: 320 samples
- Mel bands: 64
- Mel frequency range: 50-14,000 Hz
- Embedding size: 2,048
- Original AudioSet output size: 527 classes

The project loads this model through the `panns-inference` Python package. Its
implementation creates the spectrogram and log-mel features, applies the CNN14
blocks, and returns both the AudioSet scores and the embedding.

## 7. PANNs references

- Q. Kong et al., “PANNs: Large-Scale Pretrained Audio Neural Networks for
  Audio Pattern Recognition,”
  [paper](https://arxiv.org/abs/1912.10211).
- [PANNs inference implementation](https://github.com/qiuqiangkong/panns_inference).
- [PANNs AudioSet model repository](https://github.com/qiuqiangkong/audioset_tagging_cnn).
