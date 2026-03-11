#![cfg(not(target_arch = "wasm32"))]

mod model;
mod data;

use burn::{
    backend::{Autodiff, NdArray},
    data::dataloader::DataLoaderBuilder,
    data::dataset::vision::MnistDataset,
    optim::AdamConfig,
    prelude::*,
    record::{BinBytesRecorder, CompactRecorder, FullPrecisionSettings, Recorder},
    train::{
        metric::{AccuracyMetric, LossMetric},
        LearnerBuilder,
    },
};
use data::MnistBatcher;
use model::ModelConfig;

type TrainBackend = Autodiff<NdArray>;
type ValidBackend = NdArray;

fn main() {
    let device = Default::default();

    println!("Building model...");
    let model = ModelConfig::new(10).init::<TrainBackend>(&device);

    println!("Loading MNIST dataset...");
    let batcher_train = MnistBatcher::<TrainBackend>::new(device.clone());
    let batcher_valid = MnistBatcher::<ValidBackend>::new(device.clone());

    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(64)
        .shuffle(42)
        .num_workers(2)
        .build(MnistDataset::train());

    let dataloader_valid = DataLoaderBuilder::new(batcher_valid)
        .batch_size(64)
        .num_workers(2)
        .build(MnistDataset::test());

    println!("Training for 2 epochs...");
    let learner = LearnerBuilder::new("./model_weights")
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .devices(vec![device.clone()])
        .num_epochs(2)
        .summary()
        .build(model, AdamConfig::new().init(), 1e-3);

    let trained_model = learner.fit(dataloader_train, dataloader_valid);

    std::fs::create_dir_all("./model_weights").ok();

    let bytes = BinBytesRecorder::<FullPrecisionSettings>::default()
        .record(trained_model.into_record(), ())
        .expect("Failed to serialize model");

    std::fs::write("./model_weights/model_final.bin", bytes)
        .expect("Failed to write model file");

    println!("\n✅ Done! Saved to ./model_weights/model_final.bin");
}