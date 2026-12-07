use rand::RngExt;
use ndarray::{Array6, Array4, Array2, Array1, ArrayD, Ix2, Ix4, Zip, Axis, s, Slice};
use std::fs;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;


mod support_functions;

const H: usize = 72;
const W: usize = 128;
const CLASS_NAMES: [&str; 10] = [
    "Among Us",
    "Apex Legends",
    "Fortnite",
    "Forza Horizon",
    "Free Fire",
    "Genshin Impact",
    "God of War",
    "Minecraft",
    "Roblox",
    "Terraria",
];

fn load() -> Result<(Array4<f32>, Array1<u8>), Box<dyn std::error::Error>> {
    let data_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("data");
    let read_data = |name: &str| {
        let path = data_dir.join(name);
        fs::read(&path).map_err(|err| {
            std::io::Error::new(err.kind(), format!("{}: {err}", path.display()))
        })
    };
    let xb = read_data("x.bin")?;
    let yb = read_data("y.bin")?;
    let n = yb.len();
    let x: Vec<f32> = xb.iter().map(|&v| v as f32 / 255.0).collect();
    let x = Array4::from_shape_vec((n, 3, H, W), x)?;
    Ok((x, Array1::from(yb)))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let predict_only = std::env::args().any(|arg| arg == "--predict");
    // ---------- 1. 데이터 (네 load() 그대로) ----------
    let (mut x, labels) = load()?;
    x.mapv_inplace(|v| v - 0.5); // [-0.5, 0.5]로 중심 맞추기 (안 하면 ReLU가 전부 죽음)

    let mut t = Array2::<f32>::zeros((labels.len(), 10));
    for (i, &l) in labels.iter().enumerate() {
        t[[i, l as usize]] = 1.0;
    }

    // 게임마다 앞 80%는 학습용, 뒤 20%는 평가용
    let per_class = 1000; // 첫 실행은 100, 본 학습은 1000
    let (mut tr, mut te) = (Vec::new(), Vec::new());
    for c in 0..10 {
        let idx: Vec<usize> = (0..labels.len())
            .filter(|&i| labels[i] as usize == c)
            .take(per_class)
            .collect();
        let cut = idx.len() * 8 / 10;
        tr.extend_from_slice(&idx[..cut]);
        te.extend_from_slice(&idx[cut..]);
    }
    let x = x.into_dyn();
    let train_x = x.select(Axis(0), &tr);
    let train_t = t.select(Axis(0), &tr);
    let test_x = x.select(Axis(0), &te);
    let test_t = t.select(Axis(0), &te);
    drop(x);

    println!("Train X: {:?}", train_x.shape());
    println!("Test X: {:?}", test_x.shape());

    // ---------- 2. 설정 (네 Config 그대로) ----------
    let mut config = Config::default();
    config.optimizer = OptimizerKind::Adam;
    config.lr = 0.001; // 손실이 갑자기 튀면 0.0003 정도로
    config.lr_schedule = LrSchedule::Cosine;
    config.lambda1 = 0.0;
    config.lambda2 = 0.0;
    config.drop_ratio = 0.5;

    let mut net = Network::new(config);

    // ---------- 3. CNN 층 쌓기 (net.set은 Affine만 쌓으니까 직접) ----------
    // (Conv3x3 -> ReLU -> MaxPool2x2) x 2 -> Flatten -> Affine(128) -> ReLU -> DropOut -> Affine(10)
    let mut layers: Vec<(String, Layer)> = Vec::new();
    let (mut c, mut h, mut w) = (3, H, W);
    for (i, &f) in [16usize, 32].iter().enumerate() {
        let wt = he_matrix(c * 3 * 3, f).t().as_standard_layout().into_owned().into_shape((f, c, 3, 3)).unwrap();
        let conv = Convolution::new(wt, Array1::zeros(f), 1, 1, net.config.make_optimizer());
        layers.push((format!("Conv{}", i + 1), Layer::Convolution(conv)));
        layers.push((format!("ReLU{}", i + 1), Layer::ReLU(ReLU::new())));
        layers.push((format!("Pool{}", i + 1), Layer::MaxPooling(MaxPooling::new(2, 2, 2))));
        c = f;
        h /= 2;
        w /= 2;
    }
    layers.push(("Flatten".to_string(), Layer::Flatten(Flatten::new())));
    let fc1 = Affine::new(he_matrix(c * h * w, 128), Array1::zeros(128), net.config.make_optimizer());
    layers.push(("Affine1".to_string(), Layer::Affine(fc1)));
    layers.push(("ReLU3".to_string(), Layer::ReLU(ReLU::new())));
    layers.push(("DropOut1".to_string(), Layer::DropOut(DropOut::new(net.config.drop_ratio))));
    let fc2 = Affine::new(he_matrix(128, 10), Array1::zeros(10), net.config.make_optimizer());
    layers.push(("Affine2".to_string(), Layer::Affine(fc2)));
    net.config.layers = layers;
    net.config.last_layer = Some(SoftmaxWithLoss::new(Softmax::new(), CrossEntropy::new()));

    let artifacts_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts");
    fs::create_dir_all(&artifacts_dir)?;
    let weights_path = artifacts_dir.join("model_weights.bin");
    if predict_only {
        load_weights(&mut net, &weights_path)?;
        let predictions_path = artifacts_dir.join("predictions.csv");
        let test_accuracy = save_predictions(&mut net, &test_x, &test_t, &predictions_path)?;
        println!("test acc:  {:.3}", test_accuracy);
        println!("Predictions saved to {}", predictions_path.display());
        return Ok(());
    }

    // ---------- 4. 학습 (네 fit 그대로) ----------
    let epochs = 10;
    let batch_size = 32;
    let loss_history = net.fit(&train_x, &train_t, epochs, batch_size, true, 1);
    save_weights(&net, &weights_path)?;
    println!("Weights saved to {}", weights_path.display());
    
    // ---------- 5. 정확도와 테스트 예측 저장 ----------
    let eval = |net: &mut Network, x: &ArrayD<f32>, t: &Array2<f32>| -> f32 {
        let n = x.shape()[0];
        let mut correct = 0.0_f32;
        for i in (0..n).step_by(100) {
            let end = (i + 100).min(n);
            let bx = x.slice_axis(Axis(0), Slice::from(i..end)).to_owned();
            let bt = t.slice(s![i..end, ..]).to_owned();
            correct += net.accuracy(bx, bt) * (end - i) as f32;
        }
        correct / n as f32
    };
    let probe: Vec<usize> = (0..train_x.shape()[0]).step_by(8).collect(); // 학습 데이터 8장마다 1장
    println!("train acc: {:.3}", eval(&mut net, &train_x.select(Axis(0), &probe), &train_t.select(Axis(0), &probe)));
    let predictions_path = artifacts_dir.join("predictions.csv");
    let test_accuracy = save_predictions(&mut net, &test_x, &test_t, &predictions_path)?;
    println!("test acc:  {:.3}", test_accuracy);
    println!("Predictions saved to {}", predictions_path.display());

    // ---------- 6. 손실 저장 ----------
    let mut csv = String::from("epoch,loss\n");
    for (epoch, loss) in loss_history.iter().enumerate() {
        csv += &format!("{},{}\n", epoch, loss);
    }
    let loss_path = artifacts_dir.join("cnn_loss.csv");
    write_artifact(&loss_path, csv.as_bytes())?;
    println!("Loss saved to {}", loss_path.display());

    Ok(())
}

fn write_tensor(
    file: &mut impl Write,
    name: &str,
    shape: &[usize],
    values: impl Iterator<Item = f32>,
) -> std::io::Result<()> {
    let name = name.as_bytes();
    let name_len = u16::try_from(name.len())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "tensor name too long"))?;
    let rank = u8::try_from(shape.len())
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "tensor rank too large"))?;

    file.write_all(&name_len.to_le_bytes())?;
    file.write_all(name)?;
    file.write_all(&[rank])?;
    for &dimension in shape {
        let dimension = u32::try_from(dimension)
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "tensor dimension too large"))?;
        file.write_all(&dimension.to_le_bytes())?;
    }

    let expected_values = shape.iter().product::<usize>();
    let mut written_values = 0;
    for value in values {
        file.write_all(&value.to_le_bytes())?;
        written_values += 1;
    }
    if written_values != expected_values {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("tensor {name:?} has {written_values} values, expected {expected_values}"),
        ));
    }
    Ok(())
}

fn artifact_temp_path(path: &std::path::Path) -> PathBuf {
    path.with_extension(format!("tmp-{}", std::process::id()))
}

fn replace_artifact(temp_path: &std::path::Path, path: &std::path::Path) -> std::io::Result<()> {
    if path.exists() {
        fs::remove_file(path)?;
    }
    fs::rename(temp_path, path)
}

fn write_artifact(path: &std::path::Path, contents: &[u8]) -> std::io::Result<()> {
    let temp_path = artifact_temp_path(path);
    fs::write(&temp_path, contents)?;
    replace_artifact(&temp_path, path)
}

fn save_weights(network: &Network, path: &std::path::Path) -> std::io::Result<()> {
    let tensor_count: usize = network
        .config
        .layers
        .iter()
        .map(|(_, layer)| match layer {
            Layer::Affine(_) | Layer::Convolution(_) | Layer::BatchNormalization(_) => 2,
            _ => 0,
        })
        .sum();
    let tensor_count = u32::try_from(tensor_count)
        .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "too many tensors"))?;
    let temp_path = artifact_temp_path(path);
    let mut file = BufWriter::new(File::create(&temp_path)?);
    file.write_all(b"NNWGT001")?;
    file.write_all(&(H as u32).to_le_bytes())?;
    file.write_all(&(W as u32).to_le_bytes())?;
    file.write_all(&(CLASS_NAMES.len() as u32).to_le_bytes())?;
    file.write_all(&tensor_count.to_le_bytes())?;

    for (name, layer) in &network.config.layers {
        match layer {
            Layer::Affine(layer) => {
                write_tensor(&mut file, &format!("{name}.weight"), layer.w.shape(), layer.w.iter().copied())?;
                write_tensor(&mut file, &format!("{name}.bias"), layer.b.shape(), layer.b.iter().copied())?;
            }
            Layer::Convolution(layer) => {
                write_tensor(&mut file, &format!("{name}.weight"), layer.w.shape(), layer.w.iter().copied())?;
                write_tensor(&mut file, &format!("{name}.bias"), layer.b.shape(), layer.b.iter().copied())?;
            }
            Layer::BatchNormalization(layer) => {
                write_tensor(&mut file, &format!("{name}.gamma"), layer.gamma.shape(), layer.gamma.iter().copied())?;
                write_tensor(&mut file, &format!("{name}.beta"), layer.beta.shape(), layer.beta.iter().copied())?;
            }
            _ => {}
        }
    }
    file.flush()?;
    drop(file);
    replace_artifact(&temp_path, path)
}

fn read_u32(file: &mut impl Read) -> std::io::Result<u32> {
    let mut bytes = [0; 4];
    file.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_tensor(
    file: &mut impl Read,
    expected_name: &str,
    expected_shape: &[usize],
) -> std::io::Result<Vec<f32>> {
    let mut name_len = [0; 2];
    file.read_exact(&mut name_len)?;
    let mut name = vec![0; u16::from_le_bytes(name_len) as usize];
    file.read_exact(&mut name)?;
    if name != expected_name.as_bytes() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("expected tensor {expected_name}, got {}", String::from_utf8_lossy(&name)),
        ));
    }

    let mut rank = [0];
    file.read_exact(&mut rank)?;
    let mut shape = Vec::with_capacity(rank[0] as usize);
    for _ in 0..rank[0] {
        shape.push(read_u32(file)? as usize);
    }
    if shape != expected_shape {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("tensor {expected_name} has shape {shape:?}, expected {expected_shape:?}"),
        ));
    }

    let mut values = Vec::with_capacity(shape.iter().product());
    for _ in 0..shape.iter().product::<usize>() {
        let mut bytes = [0; 4];
        file.read_exact(&mut bytes)?;
        values.push(f32::from_le_bytes(bytes));
    }
    Ok(values)
}

fn load_weights(network: &mut Network, path: &std::path::Path) -> std::io::Result<()> {
    let mut file = BufReader::new(File::open(path)?);
    let mut magic = [0; 8];
    file.read_exact(&mut magic)?;
    if &magic != b"NNWGT001"
        || read_u32(&mut file)? as usize != H
        || read_u32(&mut file)? as usize != W
        || read_u32(&mut file)? as usize != CLASS_NAMES.len()
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "weight file has an incompatible format or model shape",
        ));
    }

    let expected_tensors: usize = network
        .config
        .layers
        .iter()
        .map(|(_, layer)| match layer {
            Layer::Affine(_) | Layer::Convolution(_) | Layer::BatchNormalization(_) => 2,
            _ => 0,
        })
        .sum();
    if read_u32(&mut file)? as usize != expected_tensors {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "weight file has an incompatible tensor count",
        ));
    }

    for (name, layer) in &mut network.config.layers {
        match layer {
            Layer::Affine(layer) => {
                let values = read_tensor(&mut file, &format!("{name}.weight"), layer.w.shape())?;
                layer.w = Array2::from_shape_vec(layer.w.dim(), values)
                    .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
                let values = read_tensor(&mut file, &format!("{name}.bias"), layer.b.shape())?;
                layer.b = Array1::from_vec(values);
            }
            Layer::Convolution(layer) => {
                let values = read_tensor(&mut file, &format!("{name}.weight"), layer.w.shape())?;
                layer.w = Array4::from_shape_vec(layer.w.dim(), values)
                    .map_err(|err| std::io::Error::new(std::io::ErrorKind::InvalidData, err))?;
                let values = read_tensor(&mut file, &format!("{name}.bias"), layer.b.shape())?;
                layer.b = Array1::from_vec(values);
            }
            Layer::BatchNormalization(layer) => {
                let values = read_tensor(&mut file, &format!("{name}.gamma"), layer.gamma.shape())?;
                layer.gamma = Array1::from_vec(values);
                let values = read_tensor(&mut file, &format!("{name}.beta"), layer.beta.shape())?;
                layer.beta = Array1::from_vec(values);
            }
            _ => {}
        }
    }
    let mut extra = [0];
    if file.read(&mut extra)? != 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "weight file contains unexpected trailing data",
        ));
    }
    Ok(())
}

fn save_predictions(
    network: &mut Network,
    x: &ArrayD<f32>,
    targets: &Array2<f32>,
    path: &std::path::Path,
) -> Result<f32, Box<dyn std::error::Error>> {
    let mut csv = String::from("test_index,true_label,predicted_label,confidence\n");
    let mut correct = 0;
    let sample_count = x.shape()[0];

    for start in (0..sample_count).step_by(100) {
        let end = (start + 100).min(sample_count);
        let batch = x.slice_axis(Axis(0), Slice::from(start..end)).to_owned();
        let probabilities = network.predict(batch);
        for (offset, row) in probabilities.outer_iter().enumerate() {
            let predicted = row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let target_row = targets.row(start + offset);
            let actual = target_row
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            if predicted == actual {
                correct += 1;
            }
            csv.push_str(&format!(
                "{},{},{},{:.6}\n",
                start + offset,
                CLASS_NAMES[actual],
                CLASS_NAMES[predicted],
                row[predicted]
            ));
        }
    }
    write_artifact(path, csv.as_bytes())?;
    Ok(correct as f32 / sample_count as f32)
}