mod model;

// Only include data module when NOT building for WASM
#[cfg(not(target_arch = "wasm32"))]
mod data;

use burn::{
    backend::NdArray,
    prelude::*,
    record::{BinBytesRecorder, FullPrecisionSettings, Recorder},
};
use model::ModelConfig;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct MnistModel {
    model:  model::Model<NdArray<f32>>,
    device: <NdArray<f32> as Backend>::Device,
}

#[wasm_bindgen]
impl MnistModel {
    #[wasm_bindgen(constructor)]
    pub fn new(weights: Vec<u8>) -> Self {
        let device: <NdArray<f32> as Backend>::Device = Default::default();
        let record = BinBytesRecorder::<FullPrecisionSettings>::default()
            .load(weights, &device)
            .expect("Could not load weights");
        let model = ModelConfig::new(10)
            .init::<NdArray<f32>>(&device)
            .load_record(record);
        Self { model, device }
    }

    #[wasm_bindgen]
    pub fn infer(&self, input: Vec<f32>) -> Vec<f32> {
        let tensor = Tensor::<NdArray<f32>, 1>::from_floats(
            input.as_slice(), &self.device
        ).reshape([1, 1, 28, 28]);
        let output = self.model.forward(tensor);
        let probs  = burn::tensor::activation::softmax(output, 1);
        probs.into_data().to_vec().unwrap()
    }
}