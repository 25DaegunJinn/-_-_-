use rand::RngExt;
use ndarray::{Array4, Array2, Array1, Zip, Axis};
use crate::cnn::optimizer::Optimizer;
use crate::cnn::utils::{im2col, col2im};
// ====================
// Fully Connected Layer
// ====================
pub struct Affine {
    x: Option<Array2<f32>>,
    pub(super) w: Array2<f32>,
    pub(super) b: Array1<f32>,
    dw: Option<Array2<f32>>,
    db: Option<Array1<f32>>,
    optimizer: Box<dyn Optimizer>
}
pub struct BatchNormalization {
    x_hat: Option<Array2<f32>>,
    sigma: Option<Array1<f32>>,
    pub(super) gamma: Array1<f32>,
    pub(super) beta: Array1<f32>,
    dgamma: Option<Array1<f32>>,
    dbeta: Option<Array1<f32>>,
    lr: f32
}

impl Affine {
    pub fn new(w: Array2<f32>, b: Array1<f32>, optimizer: Box<dyn Optimizer>) -> Self {
        Self { x: None, dw: None, db: None, w, b, optimizer }
    }
    pub fn forward(&mut self, x: Array2<f32>) -> Array2<f32> {
        let out = x.dot(&self.w) + &self.b;
        self.x = Some(x);
        out
    }
    pub fn backward(&mut self, dout: Array2<f32>) -> Array2<f32> {
        let x = self.x.as_ref().expect("Forward must be called before backward");

        self.dw = Some(x.t().dot(&dout));
        self.db = Some(dout.sum_axis(Axis(0)));

        let dx = dout.dot(&self.w.t());

        dx
    }
    pub fn set_lr(&mut self, lr: f32) {
        self.optimizer.set_lr(lr);
    }
    pub fn step(&mut self) {
        let w = std::mem::take(&mut self.w);
        let b = std::mem::take(&mut self.b);
        let dw = self.dw.take().expect("backward first");
        let db = self.db.take().expect("backward first");
        let (w, b) = self.optimizer.update(w, b, dw, db);
        self.w = w;
        self.b = b;
    }
}
impl BatchNormalization {
    pub fn new(size: usize, lr: f32) -> Self {
        Self { x_hat: None, sigma: None, gamma: Array1::<f32>::ones(size), beta: Array1::<f32>::zeros(size), dgamma: None, dbeta: None, lr }
    }
    pub fn forward(&mut self, x: Array2<f32>) -> Array2<f32> {
        let mu = x.sum_axis(Axis(0)) / (x.nrows() as f32);
        let sigma = (&x - &mu).mapv(|v| v.powi(2)).sum_axis(Axis(0)) / (x.nrows() as f32);
        let x_hat = (&x - &mu) / (&sigma + 1e-7).mapv(|v| v.sqrt());

        self.x_hat = Some(x_hat.clone());
        self.sigma = Some(sigma.clone());

        &x_hat * &self.gamma + &self.beta
    }
    pub fn backward(&mut self, dout: Array2<f32>) -> Array2<f32> {
        let x_hat = self.x_hat.as_ref().expect("Forward must be called before backward");
        let sigma = self.sigma.as_ref().expect("Forward must be called before backward");

        let m = dout.nrows();
        let n = dout.ncols();

        let mut dx = Array2::<f32>::zeros((m, n));
        let mut dgamma = Array1::<f32>::zeros(n);
        let mut dbeta = Array1::<f32>::zeros(n);

        for j in 0..n {
            let sum_d = dout.column(j).sum();
            let sum_dx = Zip::from(dout.column(j)).and(x_hat.column(j)).fold(0.0, |acc, &d, &x| acc + d * x);
            for i in 0..m {
                dx[[i, j]] = self.gamma[j] / (sigma[j] + 1e-7).sqrt() * (dout[[i, j]] - sum_d / m as f32 - x_hat[[i, j]] / m as f32 * sum_dx);
            }
            dgamma[j] = Zip::from(dout.column(j)).and(x_hat.column(j)).fold(0.0, |acc, &a, &b| acc + a * b);
            dbeta[j] = dout.t().row(j).iter().sum();
        }
        self.dgamma = Some(dgamma);
        self.dbeta = Some(dbeta);
        dx
    }
    pub fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    pub fn step(&mut self) {
        let dgamma = self.dgamma.take().expect("backward first");
        let dbeta = self.dbeta.take().expect("backward first");

        self.gamma = &self.gamma - self.lr * &dgamma;
        self.beta = &self.beta - self.lr * &dbeta;
    }
}

pub struct DropOut {
    drop_ratio: f32,
    scale: f32,
    mask: Option<Array2<bool>>
}


impl DropOut {
    pub fn new(drop_ratio: f32) -> Self {
        assert!((0.0..1.0).contains(&drop_ratio));
        Self { drop_ratio, scale: 1.0 / (1.0 - drop_ratio), mask: None }
    }
    pub fn forward(&mut self, x: Array2<f32>, train: bool) -> Array2<f32> {
        if !train {
            x
        } else {
            let mut rng = rand::rng();
            let mask = x.mapv(|_| rng.random::<f32>() > self.drop_ratio);
            self.mask = Some(mask.clone());
            x * mask.mapv(|v| v as u8 as f32) * self.scale
        }
    }
    pub fn backward(&mut self, dout: Array2<f32>) -> Array2<f32> {
        let mask = self.mask.as_ref().expect("Forward must be called before backward");
        dout * mask.mapv(|v| v as u8 as f32) * self.scale
    }
}
pub struct Convolution {
    col: Option<Array2<f32>>,
    x_shape: Option<(usize, usize, usize, usize)>,
    pub(super) w: Array4<f32>,
    pub(super) b: Array1<f32>,
    stride: usize,
    pad: usize,
    dw: Option<Array4<f32>>,
    db: Option<Array1<f32>>,
    optimizer: Box<dyn Optimizer>
}

impl Convolution {
    pub fn new(w: Array4<f32>, b: Array1<f32>, stride: usize, pad: usize, optimizer: Box<dyn Optimizer>) ->  Self {
        Self {
            col: None,
            x_shape: None,
            w,
            b,
            stride,
            pad,
            dw: None,
            db: None,
            optimizer
        }
    }
    pub fn forward(&mut self, x: Array4<f32>) -> Array4<f32> {
        assert!(self.stride > 0);
        let (fn_, c, fh, fw) = self.w.dim();
        self.x_shape = Some(x.dim());
        let (n, c_, h, w) = self.x_shape.unwrap();
        assert!(c == c_);
        let out_h = 1 + (h + 2 * self.pad - fh) / self.stride;
        let out_w = 1 + (w + 2 * self.pad - fw) / self.stride;
        let col = im2col(x, fh, fw, self.stride, self.pad);
        let row_w = self.w.view().into_shape((fn_, c * fw * fh)).unwrap();
        let col_w = row_w.t();
        let out = col.dot(&col_w) + &self.b;
        let mut new_out = out.into_shape((n, out_h, out_w, fn_)).unwrap();
        new_out = new_out.permuted_axes([0, 3, 1, 2]).as_standard_layout().into_owned();
        self.col = Some(col);
        new_out
    }
    pub fn backward(&mut self, dout: Array4<f32>) -> Array4<f32> {
        let col = self.col.as_ref().expect("Forward must be called before backward");
        let (fn_, c, fh, fw) = self.w.dim();
        let (n, dfn, oh, ow) = dout.dim();
        assert!(fn_ == dfn);
        let dy = dout.permuted_axes([0, 2, 3, 1]).as_standard_layout().into_owned().into_shape((n * oh * ow, fn_)).unwrap();
        let db = dy.sum_axis(Axis(0));
        let dw_col: Array2<f32> = col.t().dot(&dy);
        let dw = dw_col.t().as_standard_layout().into_owned().into_shape((fn_, c, fh, fw)).unwrap();

        let row_w = self.w.view().into_shape((fn_, c * fw * fh)).unwrap();
        let dcol = dy.dot(&row_w);
        self.dw = Some(dw);
        self.db = Some(db);
        col2im(dcol, self.x_shape.unwrap(), fh, fw, self.stride, self.pad)
    }
    pub fn set_lr(&mut self, lr: f32) {
        self.optimizer.set_lr(lr);
    }
    pub fn step(&mut self) {
        let (fn_, c, fh, fw) = self.w.dim();
        let dw = self.dw.take().expect("backward first");
        let db = self.db.take().expect("backward first");

        let w2 = std::mem::take(&mut self.w).into_shape((fn_, c * fh * fw)).unwrap();
        let dw2 = dw.into_shape((fn_, c * fh * fw)).unwrap();
        let b = std::mem::take(&mut self.b);
        let (w2, b) = self.optimizer.update(w2, b, dw2, db);
        self.w = w2.into_shape((fn_, c, fh, fw)).unwrap();
        self.b = b;
    }
}

pub struct MaxPooling {
    arg_max: Option<Array4<(usize, usize)>>,
    x_shape: Option<(usize, usize, usize, usize)>,
    pool_h: usize,
    pool_w: usize,
    stride: usize
}

impl MaxPooling {
    pub fn new(pool_h: usize, pool_w: usize, stride: usize) -> Self {
        Self {
            arg_max: None,
            x_shape: None,
            pool_h,
            pool_w,
            stride
        }
    }
    pub fn forward(&mut self, x: Array4<f32>) -> Array4<f32> {
        assert!(self.stride > 0);
        assert!(self.pool_h > 0 && self.pool_w > 0);

        self.x_shape = Some(x.dim());
        let (n, c, h, w) = self.x_shape.unwrap();

        assert!(self.pool_h <= h && self.pool_w <= w);

        let oh = (h - self.pool_h) / self.stride + 1;
        let ow = (w - self.pool_w) / self.stride + 1;

        let mut arg_max = Array4::<(usize, usize)>::default((n, c, oh, ow));
        let mut out = Array4::<f32>::zeros((n, c, oh, ow));
        for b in 0..n {
            for ch in 0..c {
                for i in 0..oh {
                    let h_start = i * self.stride;
                    for j in 0..ow {
                        let w_start = j * self.stride;
                        let mut max = f32::NEG_INFINITY;
                        for ph in 0..self.pool_h {
                            for pw in 0..self.pool_w {
                                let vh = h_start + ph;
                                let vw = w_start + pw;
                                if x[[b, ch, vh, vw]] > max {
                                    max = x[[b, ch, vh, vw]];
                                    arg_max[[b, ch, i, j]] = (vh, vw);
                                    out[[b, ch, i, j]] = max;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.arg_max = Some(arg_max);
        out
    }
    pub fn backward(&mut self, dout: Array4<f32>) -> Array4<f32> {
        let (n, c, h, w) = self.x_shape.unwrap();
        let oh = (h - self.pool_h) / self.stride + 1;
        let ow = (w - self.pool_w) / self.stride + 1;
        let mut dx = Array4::<f32>::zeros((n, c, h, w));
        let dout_idxs = self.arg_max.as_ref().unwrap();
        for b in 0..n {
            for ch in 0..c {
                for i in 0..oh {
                    for j in 0..ow {
                        let (vh, vw) = dout_idxs[[b, ch, i, j]];
                        dx[[b, ch, vh, vw]] += dout[[b, ch, i, j]];
                    }
                }
            }
        }
        dx
    }
}


pub struct Flatten {
    input_shape: Option<(usize, usize, usize, usize)>
}

impl Flatten {
    pub fn new() -> Self {
        Self { input_shape: None }
    }
    pub fn forward(&mut self, x: Array4<f32>) -> Array2<f32> {
        let (n, c, h, w) = x.dim();
        self.input_shape = Some((n, c, h, w));

        x.into_shape((n, c * h * w)).unwrap()
    }
    pub fn backward(&mut self, dout: Array2<f32>) -> Array4<f32> {
        let shape = self.input_shape.expect("Forward must be called before backward");

        dout.into_shape(shape).unwrap()
    }
}