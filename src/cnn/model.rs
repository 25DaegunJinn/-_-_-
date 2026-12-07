use ndarray::{Array2, Array1, ArrayD, Ix2, Ix4, Axis};

use crate::cnn::optimizer::Optimizer;
use crate::cnn::activation::{ReLU, Sigmoid, Softmax};
use crate::cnn::loss::{CrossEntropy, SoftmaxWithLoss};
use crate::cnn::optimizer::{Adagrad, Adam, Momentum, SGD};
use crate::cnn::layer::{Affine, DropOut, BatchNormalization, Convolution, MaxPooling, Flatten};
use crate::cnn::utils::{he_matrix, shuffled_indices};
// ====================
// LR Schedule
// ====================
#[derive(Clone, Copy)]
pub enum LrSchedule {
    Fixed,
    Linear,
    Cosine
}
pub fn learning_rate(schedule: LrSchedule, step: usize, total_steps: usize, lr: f32) -> f32 {
    if total_steps == 0 {
        return lr;
    }
    let step = step.min(total_steps);
    match schedule {
        LrSchedule::Fixed => lr,
        LrSchedule::Linear => lr * (1.0 - step as f32 / total_steps as f32),
            LrSchedule::Cosine => lr/2.0 * (1.0 + (std::f32::consts::PI * step as f32 / total_steps as f32).cos())
    }
}
// ====================
// Network
// ====================
pub enum Layer {
    Affine(Affine),
    ReLU(ReLU),
    DropOut(DropOut),
    Sigmoid(Sigmoid),
    Softmax(Softmax),
    CrossEntropy(CrossEntropy),
    SoftmaxWithLoss(SoftmaxWithLoss),
    BatchNormalization(BatchNormalization),
    Convolution(Convolution),
    MaxPooling(MaxPooling),
    Flatten(Flatten)
}

pub enum OptimizerKind { SGD, Momentum, Adagrad, Adam }

impl Layer {
    pub fn forward(&mut self, x: ArrayD<f32>, train: bool) -> ArrayD<f32> {
        match self {
            Layer::Affine(l) => l.forward(x.into_dimensionality::<Ix2>().unwrap()).into_dyn(),
            Layer::DropOut(l) => l.forward(x.into_dimensionality::<Ix2>().unwrap(), train).into_dyn(),
            Layer::Sigmoid(l) => l.forward(x.into_dimensionality::<Ix2>().unwrap()).into_dyn(),
            Layer::BatchNormalization(l) => l.forward(x.into_dimensionality::<Ix2>().unwrap()).into_dyn(),
            Layer::Convolution(l) => l.forward(x.into_dimensionality::<Ix4>().unwrap()).into_dyn(),
            Layer::MaxPooling(l) => l.forward(x.into_dimensionality::<Ix4>().unwrap()).into_dyn(),
            Layer::Flatten(l) => l.forward(x.into_dimensionality::<Ix4>().unwrap()).into_dyn(),
            Layer::ReLU(l) => l.forward(x),
            _ => x
        }
    }
    pub fn backward(&mut self, dout: ArrayD<f32>) -> ArrayD<f32> {
        match self {
            Layer::Affine(l) => l.backward(dout.into_dimensionality::<Ix2>().unwrap()).into_dyn(),
            Layer::DropOut(l) => l.backward(dout.into_dimensionality::<Ix2>().unwrap()).into_dyn(),
            Layer::Sigmoid(l) => l.backward(dout.into_dimensionality::<Ix2>().unwrap()).into_dyn(),
            Layer::BatchNormalization(l) => l.backward(dout.into_dimensionality::<Ix2>().unwrap()).into_dyn(),
            Layer::Convolution(l) => l.backward(dout.into_dimensionality::<Ix4>().unwrap()).into_dyn(),
            Layer::MaxPooling(l) => l.backward(dout.into_dimensionality::<Ix4>().unwrap()).into_dyn(),
            Layer::Flatten(l) => l.backward(dout.into_dimensionality::<Ix2>().unwrap()).into_dyn(),
            Layer::ReLU(l) => l.backward(dout),
            _ => dout
        }
    }
}
pub struct Config {
    pub layers: Vec<(String, Layer)>,
    pub last_layer: Option<SoftmaxWithLoss>,
    pub optimizer: OptimizerKind,
    pub lr: f32,
    pub lr_schedule: LrSchedule,
    pub lambda1: f32,
    pub lambda2: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub momentum: f32,
    pub drop_ratio: f32,
}
pub struct Network {
    pub(super) config: Config
}
impl Default for Config {
    fn default() -> Self {
        Self { layers: Vec::new(), last_layer: None, optimizer: OptimizerKind::SGD, lr: 0.01, lr_schedule: LrSchedule::Fixed, lambda1: 0.001, lambda2: 0.001, beta1: 0.9, beta2: 0.999, momentum: 0.9, drop_ratio: 0.0 }
    }
}
impl Config {
    pub fn make_optimizer(&self) -> Box<dyn Optimizer> {
        match self.optimizer {
            OptimizerKind::SGD => Box::new(SGD::new(self.lr, self.lambda1, self.lambda2)),
            OptimizerKind::Momentum => Box::new(Momentum::new(self.lr, self.lambda1, self.lambda2, self.momentum)),
            OptimizerKind::Adagrad => Box::new(Adagrad::new(self.lr, self.lambda1, self.lambda2)),
            OptimizerKind::Adam => Box::new(Adam::new(self.lr, self.lambda1, self.lambda2, self.beta1, self.beta2)),
        }
    }
}
impl Network {
    pub fn new(config: Config) -> Self {
        Self { config }
    }
    pub fn set(&mut self, input_size: usize, hidden_size: Vec<usize>, output_size: usize) {
        let mut layers: Vec<(String, Layer)> = Vec::new();

        // layers.push(("Flatten".to_string(), Layer::Flatten(Flatten::new())));

        let mut sizes = vec![input_size];
        sizes.extend(hidden_size);
        sizes.push(output_size);
        for (n, window) in sizes.windows(2).enumerate() {
            let cols = window[1];

            let matrix = he_matrix(window[0], window[1]);
            let bias = Array1::zeros(cols);

            let affine_struct = Affine::new(matrix, bias, self.config.make_optimizer());
            let affine_layer = Layer::Affine(affine_struct);

            layers.push((format!("Affine{}", n + 1), affine_layer));
            if n != sizes.len() - 2 {
                let bn_struct = BatchNormalization::new(cols, self.config.lr);
                let bn_layer = Layer::BatchNormalization(bn_struct);

                let relu_struct = ReLU::new();
                let relu_layer = Layer::ReLU(relu_struct);

                let dropout_struct = DropOut::new(self.config.drop_ratio);
                let dropout_layer = Layer::DropOut(dropout_struct);

                layers.push((format!("BatchNormalization{}", n + 1), bn_layer));
                layers.push((format!("ReLU{}", n + 1), relu_layer));
                layers.push((format!("DropOut{}", n + 1), dropout_layer));
            }
        }
        let softmax = Softmax::new();
        let cee = CrossEntropy::new();
        let softmaxwithloss_layer = SoftmaxWithLoss::new(softmax, cee);
        self.config.layers = layers;
        self.config.last_layer = Some(softmaxwithloss_layer);
    }
    pub fn forward(&mut self, mut batch_x: ArrayD<f32>, batch_y: Array2<f32>, train: bool) -> Array1<f32> {
        for (_, layer) in self.config.layers.iter_mut() {
            batch_x = layer.forward(batch_x, train);
        }
        let loss_layer = self.config.last_layer.as_mut().unwrap();
        loss_layer.forward(batch_x.into_dimensionality::<Ix2>().unwrap(), batch_y)
    }
    pub fn backward(&mut self) {
        let loss_layer = self.config.last_layer.as_mut().unwrap();
        let mut dout = loss_layer.backward().into_dyn();
        for (_, layer) in self.config.layers.iter_mut().rev() {
            dout = layer.backward(dout);
        }
    }
    pub fn fit(&mut self, x: &ArrayD<f32>, y: &Array2<f32>, epochs: usize, batch_size: usize, verbose: bool, log_interval: usize) -> Vec<f32> {
        let mut total_loss = 0.0_f32;
        let steps_per_epoch = (x.shape()[0] + batch_size - 1) / batch_size;
        let total_steps = steps_per_epoch * epochs;
        let mut step = 0;
        let mut loss_history = Vec::new();
        for epoch in 0..epochs {
            let order = shuffled_indices(x.shape()[0]);
            for i in (0..x.shape()[0]).step_by(batch_size) {
                let end = (i + batch_size).min(x.shape()[0]);
                let batch_x = x.select(Axis(0), &order[i..end]);
                let batch_y = y.select(Axis(0), &order[i..end]);
                let current_lr = learning_rate(
                    self.config.lr_schedule,
                    step,
                    total_steps,
                    self.config.lr,
                );
                let loss = self.forward(batch_x, batch_y, true);

                let mut reg = 0.0_f32;
                if self.config.lambda1 != 0.0 || self.config.lambda2 != 0.0 {
                    let mut l1 = 0.0;
                    let mut l2 = 0.0;

                    for (_, layer) in self.config.layers.iter() {
                        if let Layer::Affine(a) = layer {
                            l1 += a.w.iter().map(|v| v.abs()).sum::<f32>();
                            l2 += a.w.iter().map(|v| v * v).sum::<f32>();
                        }
                    }

                    reg = self.config.lambda1 * l1 + self.config.lambda2 / 2.0 * l2;
                }
                total_loss = loss.mean().unwrap() + reg;
                self.backward();
                for (_, layer) in self.config.layers.iter_mut() {
                    match layer {
                        Layer::Affine(a) => {
                            a.set_lr(current_lr);
                            a.step();
                        },
                        Layer::BatchNormalization(bn) => {
                            bn.set_lr(current_lr);
                            bn.step()
                        },
                        Layer::Convolution(c) => {
                            c.set_lr(current_lr);
                            c.step()
                        },
                        _ => {}
                    }
                }
                step += 1;
            }
            if verbose && epoch % log_interval == 0 {
                loss_history.push(total_loss);
                println!("epoch {}: {}", epoch, total_loss);
            }
        }
        loss_history
    }
    pub fn predict(&mut self, mut x: ArrayD<f32>) -> Array2<f32> {
        for (_, layer) in self.config.layers.iter_mut() {
            x = layer.forward(x, false);
        }
        self.config.last_layer.as_mut().unwrap().softmax.forward(x.into_dimensionality::<Ix2>().unwrap())
    }
    pub fn accuracy(&mut self, x: ArrayD<f32>, t: Array2<f32>) -> f32 {
        let y = self.predict(x.clone());
        let mut correct = 0.0;

        for i in 0..x.shape()[0] {
            let predicted = y.row(i).iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            let answer = t.row(i).iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;

            if predicted == answer {
                correct += 1.0;
            }
        }
        correct / x.shape()[0] as f32
    }
    pub fn set_cnn(&mut self, height: usize, width: usize) {
        let mut layers: Vec<(String, Layer)> = Vec::new();

        let (mut c, mut h, mut w) = (3, height, width);

        for (i, &f) in [16usize, 32].iter().enumerate() {
            let wt = he_matrix(c * 3 * 3, f)
                .t()
                .as_standard_layout()
                .into_owned()
                .into_shape_with_order((f, c, 3, 3))
                .unwrap();

            let conv = Convolution::new(
                wt,
                Array1::zeros(f),
                1,
                1,
                self.config.make_optimizer(),
            );

            layers.push((
                format!("Conv{}", i + 1),
                Layer::Convolution(conv),
            ));

            layers.push((
                format!("ReLU{}", i + 1),
                Layer::ReLU(ReLU::new()),
            ));

            layers.push((
                format!("Pool{}", i + 1),
                Layer::MaxPooling(MaxPooling::new(2, 2, 2)),
            ));

            c = f;
            h /= 2;
            w /= 2;
        }

        layers.push(("Flatten".to_string(), Layer::Flatten(Flatten::new())));

        let fc1 = Affine::new(
            he_matrix(c * h * w, 128),
            Array1::zeros(128),
            self.config.make_optimizer(),
        );

        layers.push(("Affine1".to_string(), Layer::Affine(fc1)));
        layers.push(("ReLU3".to_string(), Layer::ReLU(ReLU::new())));
        layers.push((
            "DropOut1".to_string(),
            Layer::DropOut(DropOut::new(self.config.drop_ratio)),
        ));

        let fc2 = Affine::new(
            he_matrix(128, 10),
            Array1::zeros(10),
            self.config.make_optimizer(),
        );

        layers.push(("Affine2".to_string(), Layer::Affine(fc2)));

        self.config.layers = layers;
        self.config.last_layer = Some(
            SoftmaxWithLoss::new(Softmax::new(), CrossEntropy::new()),
        );
    }
}