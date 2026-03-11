use burn::{
    nn::{
        conv::{Conv2d, Conv2dConfig},
        pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig},
        Dropout, DropoutConfig, Linear, LinearConfig,
        Relu,
    },
    prelude::*,
};

// ── Model struct ──────────────────────────────────────────────────
#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    conv1:      Conv2d<B>,
    conv2:      Conv2d<B>,
    pool:       AdaptiveAvgPool2d,
    dropout:    Dropout,
    linear1:    Linear<B>,
    linear2:    Linear<B>,
    activation: Relu,
}

// ── Config ────────────────────────────────────────────────────────
#[derive(Config, Debug)]
pub struct ModelConfig {
    num_classes: usize,
    #[config(default = "0.3")]
    dropout: f64,
}

impl ModelConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> Model<B> {
        Model {
            conv1:      Conv2dConfig::new([1, 8],  [3, 3]).init(device),
            conv2:      Conv2dConfig::new([8, 16], [3, 3]).init(device),
            pool:       AdaptiveAvgPool2dConfig::new([8, 8]).init(),
            dropout:    DropoutConfig::new(self.dropout).init(),
            linear1:    LinearConfig::new(16 * 8 * 8, 128).init(device),
            linear2:    LinearConfig::new(128, self.num_classes).init(device),
            activation: Relu::new(),
        }
    }
}

// ── Forward pass ──────────────────────────────────────────────────
impl<B: Backend> Model<B> {
    pub fn forward(&self, images: Tensor<B, 4>) -> Tensor<B, 2> {
        let x = self.conv1.forward(images);
        let x = self.activation.forward(x);
        let x = self.conv2.forward(x);
        let x = self.activation.forward(x);
        let x = self.pool.forward(x);
        let x = self.dropout.forward(x);

        let [b, c, h, w] = x.dims();
        let x = x.reshape([b, c * h * w]);

        let x = self.linear1.forward(x);
        let x = self.activation.forward(x);
        let x = self.dropout.forward(x);

        self.linear2.forward(x)
    }

    // Only compiled when NOT building for WASM
    #[cfg(not(target_arch = "wasm32"))]
    pub fn forward_classification(
        &self,
        images:  Tensor<B, 4>,
        targets: Tensor<B, 1, Int>,
    ) -> burn::train::ClassificationOutput<B> {
        let output = self.forward(images);
        let loss = burn::nn::loss::CrossEntropyLossConfig::new()
            .init(&output.device())
            .forward(output.clone(), targets.clone());
        burn::train::ClassificationOutput::new(loss, output, targets)
    }
}

// ── Batch struct — only for training ─────────────────────────────
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Debug)]
pub struct MnistBatch<B: Backend> {
    pub images:  Tensor<B, 4>,
    pub targets: Tensor<B, 1, Int>,
}

// ── TrainStep — only for training ────────────────────────────────
#[cfg(not(target_arch = "wasm32"))]
impl<B: burn::tensor::backend::AutodiffBackend>
    burn::train::TrainStep<MnistBatch<B>, burn::train::ClassificationOutput<B>> for Model<B>
{
    fn step(&self, batch: MnistBatch<B>)
        -> burn::train::TrainOutput<burn::train::ClassificationOutput<B>>
    {
        let item = self.forward_classification(batch.images, batch.targets);
        burn::train::TrainOutput::new(self, item.loss.backward(), item)
    }
}

// ── ValidStep — only for training ────────────────────────────────
#[cfg(not(target_arch = "wasm32"))]
impl<B: Backend>
    burn::train::ValidStep<MnistBatch<B>, burn::train::ClassificationOutput<B>> for Model<B>
{
    fn step(&self, batch: MnistBatch<B>) -> burn::train::ClassificationOutput<B> {
        self.forward_classification(batch.images, batch.targets)
    }
}