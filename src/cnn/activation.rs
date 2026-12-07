use ndarray::{Array2, ArrayD, Zip, Axis};
// ====================
// Active Function
// ====================
pub struct ReLU {
    mask: Option<ArrayD<bool>>
}
pub struct Sigmoid {
    y: Option<Array2<f32>>
}
pub struct Softmax {
    y: Option<Array2<f32>>
}

impl ReLU {
    pub fn new() -> Self {
        Self { mask: None }
    }
    pub fn forward(&mut self, x: ArrayD<f32>) -> ArrayD<f32> {
        self.mask = Some(x.mapv(|e| e <= 0.0));
        x.mapv(|e| e.max(0.0))
    }
    pub fn backward(&mut self, dout: ArrayD<f32>) -> ArrayD<f32> {
        let mask = self.mask.as_ref().expect("Forward must be called before backward");
        Zip::from(&dout).and(mask).map_collect(|&d, &m| if m { 0.0 } else { d })
    }
}
impl Sigmoid {
    pub fn new() -> Self {
        Self { y: None }
    }
    pub fn forward(&mut self, x_list: Array2<f32>) -> Array2<f32> {
        let out = x_list.mapv(|x| 1.0 / (1.0 + (-x).exp()));
        self.y = Some(out.clone());
        out
    }
    pub fn backward(&mut self, dout: Array2<f32>) -> Array2<f32> {
        let y = self.y.as_ref().expect("Forward must be called before backward");
        Zip::indexed(dout.view()).map_collect(|(i, j), &e| {
            e * y[[i, j]] * (1.0 - y[[i, j]])
        })
    }
}
impl Softmax {
    pub fn new() -> Self {
        Self { y: None }
    }
    pub fn forward(&mut self, mut x: Array2<f32>) -> Array2<f32> {
        let max_per_row = x.map_axis(Axis(1), |v| {
            v.fold(f32::NEG_INFINITY, |max_val, &e| max_val.max(e))
        });

        for (mut row, &max_val) in x.axis_iter_mut(Axis(0)).zip(max_per_row.iter()) {
            row -= max_val;
        }

        x.mapv_inplace(|v| v.exp());
        let sum_per_row = x.sum_axis(Axis(1));

        for (mut row, &sum_val) in x.axis_iter_mut(Axis(0)).zip(sum_per_row.iter()) {
            row /= sum_val;
        }

        self.y = Some(x.clone());
        x
    }
    pub fn backward(&mut self, dout: Array2<f32>) -> Array2<f32> {
        let y = self.y.as_ref().expect("Forward must be called before backward");

        Zip::indexed(dout.view()).map_collect(|(i, j), _| {
            let dout_row = dout.row(i);
            dout_row.indexed_iter().fold(0.0, |acc, (k, &e)| {
                let gradient = if j == k {
                    y[[i, j]] * (1.0 - y[[i, j]])
                } else {
                    - y[[i, j]] * y[[i, k]]
                };

                acc + e * gradient
            })
        })
    }
}