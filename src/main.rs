use ndarray::{Array1, Zip};
use rand::rngs::StdRng;
use rand::SeedableRng;
use rand_distr::{Distribution, Normal};

fn run(t_max: f64, sigma: f64) -> (f64, f64, f64, f64) {
    let mut ks = Vec::with_capacity(10);
    let mut cs = Vec::with_capacity(10);
    for seed in 0..10 {
        let mut rng = StdRng::seed_from_u64(seed);
        let (ts, xs) = make_data(20, t_max, sigma, &mut rng);
        let (k, c) = fit(&ts, &xs);
        ks.push(k);
        cs.push(c);
    }
    let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
    let sd = |v: &Vec<f64>| { 
        let m = mean(v);
        let n = v.len();
        (v.iter().map(|x| (x - m).powf(2.0)).sum::<f64>() / (n - 1) as f64).sqrt()
    };
    (mean(&ks), sd(&ks), mean(&cs), sd(&cs))
}
fn main() {
    for &t_max in &[2.0, 5.0, 10.0] {
        for &sigma in &[0.01, 0.05, 0.1, 0.2] {
            let (mk, sk, mc, sc) = run(t_max, sigma);
            println!("| {} | {} | {:.4} ± {:.4} | {:.4} ± {:.4} |", t_max, sigma, mk, sk, mc, sc);
        }
    }
}

fn fit(ts: &[f64], xs: &[f64]) -> (f64, f64) {
    let mut adam = Adam::new(0.01, 0.9, 0.999);
    let mut p = vec![3.0, 0.1];

    for _ in 1..=3000 {
        let (dk, dc) = num_grad(p[0], p[1], &ts, &xs);
        p = adam.update(Array1::from_vec(p), Array1::from_vec(vec![dk, dc])).to_vec();

        p[1] = p[1].max(0.0);
        let kmin = p[1] * p[1] / 4.0 + 1e-6;
        if p[0] < kmin { p[0] = kmin; }
    }

    (p[0], p[1])
}

fn x_model(t: f64, k: f64, c: f64, m: f64) -> f64 {
    let gamma = c / (2.0 * m);
    let w_prime = (k/m - gamma * gamma).sqrt();
    (-gamma * t).exp() * ((w_prime * t).cos() + gamma / w_prime * (w_prime * t).sin())
}

fn make_data(n: usize, t_max: f64, sigma: f64, rng: &mut StdRng) -> (Vec<f64>, Vec<f64>) {
    let mut ts = Vec::with_capacity(n);
    let mut xs = Vec::with_capacity(n);
    let normal = Normal::new(0.0, sigma).unwrap();
    for i in 0..n {
        let t = t_max * i as f64 / (n - 1) as f64;
        let noise = normal.sample(rng);
        let x = x_model(t, 4.0, 0.4, 1.0) + noise;
        ts.push(t);
        xs.push(x);
    }
    (ts, xs)
}

fn loss(k: f64, c: f64, ts: &[f64], xs: &[f64]) -> f64 {
    let mut sum = 0.0;
    for (t, x) in ts.iter().zip(xs.iter()) {
        sum += (x_model(*t, k, c, 1.0) - x).powf(2.0);
    }
    sum / ts.len() as f64
}

fn num_grad(k: f64, c: f64, ts: &[f64], xs: &[f64]) -> (f64, f64) {
    let h = 1e-6;
    let dk = (loss(k + h, c, ts, xs) - loss(k - h, c, ts, xs)) / (2.0 * h);
    let dc = (loss(k, c + h, ts, xs) - loss(k, c - h, ts, xs)) / (2.0 * h);
    (dk, dc)
}

#[derive(Clone)]
pub struct Adam {
    lr: f64,
    beta1: f64,
    beta2: f64,
    mb: Option<Array1<f64>>,
    vb: Option<Array1<f64>>,
    t: i32,
}

impl Adam {
    pub fn new(lr: f64, beta1: f64, beta2: f64) -> Self {
        Self { lr, mb: None, vb: None, t: 0, beta1, beta2 }
    }
    fn update(&mut self, mut b: Array1<f64>, db: Array1<f64>) -> Array1<f64> {
        if self.mb.is_none() {
            self.mb = Some(Array1::zeros(b.dim()))
        }
        if self.vb.is_none() {
            self.vb = Some(Array1::zeros(b.dim()))
        }

        self.t += 1;

        if let (Some(mb), Some(vb)) = (&mut self.mb, &mut self.vb) {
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

        b
    }
}