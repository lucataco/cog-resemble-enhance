# ResembleAI/resemble-enhance Cog model

This is an implementation of [ResembleAI/resemble-enhance](https://github.com/resemble-ai/resemble-enhance) as a [Cog](https://github.com/replicate/cog) model.

## Development

Follow the [model pushing guide](https://replicate.com/docs/guides/push-a-model) to push your own model to [Replicate](https://replicate.com).
    
## Basic Usage

Download the weight into a resemble folder

    huggingface-cli download ResembleAI/resemble-enhance --local-dir resemble

Run prediction:

    cog predict -i input_audio=@demo.mp3

## License

The code in this repository is licensed under the [Apache License 2.0](LICENSE).

The model weights are not covered by this license. [ResembleAI/resemble-enhance](https://huggingface.co/ResembleAI/resemble-enhance) is released under the [MIT](https://github.com/resemble-ai/resemble-enhance/blob/main/LICENSE) license.
