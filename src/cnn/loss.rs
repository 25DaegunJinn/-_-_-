use ndarray::{Array2, Array1, Axis};
use crate::cnn::activation::Softmax;
// ====================
// Loss Function
// ====================
pub struct CrossEntropy {
    p: Option<Array2<f32>>,
    q: Option<Array2<f32>>
}

impl CrossEntropy {
    pub fn new() -> Self {
        Self { p: None, q: None }
    }
    pub fn forward(&mut self, p: Array2<f32>, q: Array2<f32>) -> Array1<f32> {
        self.p = Some(p.clone());
        self.q = Some(q.clone());
        -(&q * &p.mapv(|v| (v + 1e-7).ln())).sum_axis(Axis(1))
    }
    pub fn backward(&mut self, dout: Array1<f32>) -> Array2<f32> {
        let p = self.p.as_ref().expect("Forward must be called before backward");
        let q = self.q.as_ref().expect("Forward must be called before backward");
        -(&dout.insert_axis(Axis(1)) * q / &(p + 1e-7))
    }
}
// ====================
// Output Layer
// ====================
pub struct SoftmaxWithLoss {
    pub(super) softmax: Softmax,
    cee: CrossEntropy,
    p: Option<Array2<f32>>,
    q: Option<Array2<f32>>
}
impl SoftmaxWithLoss {
    pub fn new(softmax: Softmax, cee: CrossEntropy) ->  Self {
        Self { p: None, q: None, softmax, cee }
    }
    pub fn forward(&mut self, x: Array2<f32>, q: Array2<f32>) -> Array1<f32> {
        let p = self.softmax.forward(x);
        let loss = self.cee.forward(p.clone(), q.clone());

        self.p = Some(p);
        self.q = Some(q);

        loss
    }
    pub fn backward(&self) -> Array2<f32> {
        let p = self.p.as_ref().expect("Forward must be called before backward");
        let q = self.q.as_ref().expect("Forward must be called before backward");

        (p - q) / p.nrows() as f32
    }
}