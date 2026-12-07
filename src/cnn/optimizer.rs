use ndarray::{Array2, Array1, Zip};
use crate::cnn::utils::sign;
// ====================
// Optimize Function
// ====================
pub trait Optimizer: Send {
    fn set_lr(&mut self, lr: f32);
    fn update(&mut self, w: Array2<f32>, b: Array1<f32>, dw: Array2<f32>, db: Array1<f32>) -> (Array2<f32>, Array1<f32>);
}
#[derive(Clone)]
pub struct SGD {
    lr: f32,
    lambda1: f32,
    lambda2: f32
}
#[derive(Clone)]
pub struct Momentum {
    momentum: f32,
    lr: f32,
    vw: Option<Array2<f32>>,
    vb: Option<Array1<f32>>,
    lambda1: f32,
    lambda2: f32
}
#[derive(Clone)]
pub struct Adagrad {
    lr: f32,
    hw: Option<Array2<f32>>,
    hb: Option<Array1<f32>>,
    lambda1: f32,
    lambda2: f32
}
#[derive(Clone)]
pub struct Adam {
    lr: f32,
    beta1: f32,
    beta2: f32,
    mw: Option<Array2<f32>>,
    mb: Option<Array1<f32>>,
    vw: Option<Array2<f32>>,
    vb: Option<Array1<f32>>,
    t: i32,
    lambda1: f32,
    lambda2: f32
}

impl SGD {
    pub fn new(lr: f32, lambda1: f32, lambda2: f32) -> Self {
        Self { lr, lambda1, lambda2 }
    }
}
impl Optimizer for SGD {
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    fn update(&mut self, mut w: Array2<f32>, mut b: Array1<f32>, mut dw: Array2<f32>, db: Array1<f32>) -> (Array2<f32>, Array1<f32>) {
        let w_sign = w.mapv(sign);
        dw = dw + (self.lambda1 * &w_sign) + (self.lambda2 * &w);
        w = w - (self.lr * &dw);
        b = b - (self.lr * &db);

        (w, b)
    }
}
impl Momentum {
    pub fn new(lr: f32, lambda1: f32, lambda2: f32, momentum: f32) -> Self {
        Self { lr, vw: None, vb: None, lambda1, lambda2, momentum }
    }
}
impl Optimizer for Momentum {
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    fn update(&mut self, mut w: Array2<f32>, mut b: Array1<f32>, mut dw: Array2<f32>, db: Array1<f32>) -> (Array2<f32>, Array1<f32>) {
        if self.vw.is_none() {
            self.vw = Some(Array2::zeros(w.dim()))
        }
        if self.vb.is_none() {
            self.vb = Some(Array1::zeros(b.dim()))
        }

        let w_sign = w.mapv(sign);
        dw = dw + (self.lambda1 * &w_sign) + (self.lambda2 * &w);

        if let (Some(vw), Some(vb)) = (&mut self.vw, &mut self.vb) {
            *vw = (self.momentum * &*vw) - (self.lr * &dw);
            w = w + &*vw;
            *vb = (self.momentum * &*vb) - (self.lr * &db);
            b = b + &*vb;
        }

        (w, b)
    }
}
impl Adagrad {
    pub fn new(lr: f32, lambda1: f32, lambda2: f32) -> Self {
        Self { lr, hw: None, hb: None, lambda1, lambda2 }
    }
}
impl Optimizer for Adagrad {
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    fn update(&mut self, mut w: Array2<f32>, mut b: Array1<f32>, mut dw: Array2<f32>, db: Array1<f32>) -> (Array2<f32>, Array1<f32>) {
        if self.hw.is_none() {
            self.hw = Some(Array2::zeros(w.dim()))
        }
        if self.hb.is_none() {
            self.hb = Some(Array1::zeros(b.dim()))
        }

        let w_sign = w.mapv(sign);
        dw = dw + (self.lambda1 * &w_sign) + (self.lambda2 * &w);

        if let (Some(hw), Some(hb)) = (&mut self.hw, &mut self.hb) {
            Zip::from(hw)
                .and(&mut w)
                .and(&dw)
                .for_each(|h_val, w_val, &dw_val| {
                    *h_val += dw_val * dw_val;
                    *w_val -= dw_val * self.lr / (h_val.sqrt() + 1e-7);
                });
            Zip::from(hb)
                .and(&mut b)
                .and(&db)
                .for_each(|h_val, b_val, &db_val| {
                    *h_val += db_val * db_val;
                    *b_val -= db_val * self.lr / (h_val.sqrt() + 1e-7);
                });
        }

        (w, b)
    }
}
impl Adam {
    pub fn new(lr: f32, lambda1: f32, lambda2: f32, beta1: f32, beta2: f32) -> Self {
        Self { lr, mw: None, mb: None, vw: None, vb: None, t: 0, lambda1, lambda2, beta1, beta2 }
    }
}
impl Optimizer for Adam {
    fn set_lr(&mut self, lr: f32) {
        self.lr = lr;
    }
    fn update(&mut self, mut w: Array2<f32>, mut b: Array1<f32>, mut dw: Array2<f32>, db: Array1<f32>) -> (Array2<f32>, Array1<f32>) {
        if self.mw.is_none() {
            self.mw = Some(Array2::zeros(w.dim()))
        }
        if self.mb.is_none() {
            self.mb = Some(Array1::zeros(b.dim()))
        }
        if self.vw.is_none() {
            self.vw = Some(Array2::zeros(w.dim()))
        }
        if self.vb.is_none() {
            self.vb = Some(Array1::zeros(b.dim()))
        }

        self.t += 1;
        let w_sign = w.mapv(sign);
        dw = dw + (self.lambda1 * &w_sign) + (self.lambda2 * &w);

        if let (Some(mw), Some(mb), Some(vw), Some(vb)) = (&mut self.mw, &mut self.mb, &mut self.vw, &mut self.vb) {
            Zip::from(mw)
                .and(vw)
                .and(&mut w)
                .and(&dw)
                .for_each(|m_val, v_val, w_val, &dw_val| {
                    *m_val = (self.beta1 * *m_val) + (1.0 - self.beta1) * dw_val;
                    *v_val = (self.beta2 * *v_val) + (1.0 - self.beta2) * (dw_val * dw_val);

                    let m_hat = *m_val / (1.0 - self.beta1.powi(self.t));
                    let v_hat = *v_val / (1.0 - self.beta2.powi(self.t));
                    *w_val -= (self.lr * m_hat) / (v_hat.sqrt() + 1e-7);
                });

            Zip::from(mb)
                .and(vb)
                .and(&mut b)
                .and(&db)
                .for_each(|m_val, v_val, b_val, &db_val| {
                    *m_val = (self.beta1 * *m_val) + (1.0 - self.beta1) * db_val;
                    *v_val = (self.beta2 * *v_val) + (1.0 - self.beta2) * (db_val * db_val);

                    let m_hat = *m_val / (1.0 - self.beta1.powi(self.t));
                    let v_hat = *v_val / (1.0 - self.beta2.powi(self.t));
                    *b_val -= (self.lr * m_hat) / (v_hat.sqrt() + 1e-7);
                });
        }

        (w, b)
    }
}