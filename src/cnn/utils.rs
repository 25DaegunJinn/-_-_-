use rand::RngExt;
use ndarray::{Array6, Array4, Array2, s};
// Support Function
// ====================
pub fn random_matrix(rows: usize, cols:usize) -> Vec<f32> {
    let mut rng = rand::rng();

    (0..(rows * cols))
        .map(|_| rng.random::<f32>())
        .collect()
}
pub fn he_matrix(rows: usize, cols: usize) -> Array2<f32> {
    let mut rng = rand::rng();
    let limit = (6.0 / rows as f32).sqrt();
    Array2::from_shape_fn((rows, cols), |_| (rng.random::<f32>() * 2.0 - 1.0) * limit)
}
pub fn shuffled_indices(n: usize) -> Vec<usize> {
    let mut rng = rand::rng();
    let mut idx: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = ((rng.random::<f64>() * (i + 1) as f64) as usize).min(i);
        idx.swap(i, j);
    }
    idx
}
pub fn sign(x: f32) -> f32 {
    if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }
}
pub fn im2col(x: Array4<f32>, fh: usize, fw: usize, stride: usize, pad: usize) -> Array2<f32> {
    let (n, c, h, w) = x.dim();
    let oh = (h + 2 * pad - fh) / stride + 1;
    let ow = (w + 2 * pad - fw) / stride + 1;
    let mut padded = Array4::<f32>::zeros((n, c, h + pad * 2, w + pad * 2));
    padded.slice_mut(s![.., .., pad..pad + h, pad..pad + w]).assign(&x);

    let mut col6 = Array6::<f32>::zeros((n, c, fh, fw, oh, ow));
    let st = stride as isize;
    for p in 0..fh {
        let p_max = p + stride * oh;
        for q in 0..fw {
            let q_max = q + stride * ow;
            let view = padded.slice(s![.., .., p..p_max;st, q..q_max;st]);
            col6.slice_mut(s![.., .., p, q, .., ..]).assign(&view);
        }
    }
    let permuted = col6.permuted_axes([0, 4, 5, 1, 2, 3]);
    permuted.as_standard_layout()
        .into_owned()
        .into_shape((n * oh * ow, c * fh  * fw))
        .unwrap()
}
pub fn col2im(col: Array2<f32>, x_shape: (usize, usize, usize, usize), fh: usize, fw: usize, stride: usize, pad: usize) -> Array4<f32> {
    let (n, c, h, w) = x_shape;
    let oh = (h + 2 * pad - fh) / stride + 1;
    let ow = (w + 2 * pad - fw) / stride + 1;
    let st = stride as isize;

    let col6 = col.view().into_shape((n, oh, ow, c, fh, fw)).unwrap().permuted_axes([0, 3, 4, 5, 1, 2]);

    let mut padded = Array4::<f32>::zeros((n, c, h + 2 * pad, w + 2 * pad));
    for p in 0..fh {
        let p_max = p + stride * oh;
        for q in 0..fw {
            let q_max = q + stride * ow;
            let mut target = padded.slice_mut(s![.., .., p..p_max;st, q..q_max;st]);
            target += &col6.slice(s![.., .., p, q, .., ..]);
        }
    }
    padded.slice(s![.., .., pad..pad + h, pad..pad + w]).to_owned()
}