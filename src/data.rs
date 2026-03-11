#![cfg(not(target_arch = "wasm32"))]

use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::vision::{MnistDataset, MnistItem},
    },
    prelude::*,
};
use crate::model::MnistBatch;

#[derive(Clone)]
pub struct MnistBatcher<B: Backend> {
    device: B::Device,
}

impl<B: Backend> MnistBatcher<B> {
    pub fn new(device: B::Device) -> Self {
        Self { device }
    }
}

impl<B: Backend> Batcher<MnistItem, MnistBatch<B>> for MnistBatcher<B> {
    fn batch(&self, items: Vec<MnistItem>) -> MnistBatch<B> {
        let images = items.iter().map(|item| {
            let flat: Vec<f32> = item.image.iter().flatten().copied().collect();
            Tensor::<B, 1>::from_floats(flat.as_slice(), &self.device)
                .reshape([1, 1, 28, 28])
        }).collect::<Vec<_>>();

        let targets = items.iter().map(|item| {
            Tensor::<B, 1, Int>::from_ints([item.label as i32], &self.device)
        }).collect::<Vec<_>>();

        let images  = Tensor::cat(images,  0) / 255.0;
        let targets = Tensor::cat(targets, 0);

        MnistBatch { images, targets }
    }
}