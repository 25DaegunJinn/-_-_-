use ndarray::{Array4, Array2, Array1, ArrayD, Axis, Slice};
use std::fs;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::PathBuf;

use crate::cnn::model::{Network, Layer};
use crate::ModelConfig;

pub fn write_tensor(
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

pub fn artifact_temp_path(path: &std::path::Path) -> PathBuf {
    path.with_extension(format!("tmp-{}", std::process::id()))
}

pub fn replace_artifact(temp_path: &std::path::Path, path: &std::path::Path) -> std::io::Result<()> {
    if path.exists() {
        fs::remove_file(path)?;
    }
    fs::rename(temp_path, path)
}

pub fn write_artifact(path: &std::path::Path, contents: &[u8]) -> std::io::Result<()> {
    let temp_path = artifact_temp_path(path);
    fs::write(&temp_path, contents)?;
    replace_artifact(&temp_path, path)
}

pub fn read_u32(file: &mut impl Read) -> std::io::Result<u32> {
    let mut bytes = [0; 4];
    file.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

pub fn read_tensor(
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

pub fn save_weights(
    network: &Network,
    path: &std::path::Path,
    config: &ModelConfig,
) -> std::io::Result<()> {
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
    file.write_all(&(config.height as u32).to_le_bytes())?;
    file.write_all(&(config.width as u32).to_le_bytes())?;
    file.write_all(&(config.class_names.len() as u32).to_le_bytes())?;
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

pub fn load_weights(
    network: &mut Network,
    path: &std::path::Path,
    config: &ModelConfig,
) -> std::io::Result<()> {
    let mut file = BufReader::new(File::open(path)?);
    let mut magic = [0; 8];
    file.read_exact(&mut magic)?;
    if &magic != b"NNWGT001"
        || read_u32(&mut file)? as usize != config.height
        || read_u32(&mut file)? as usize != config.width
        || read_u32(&mut file)? as usize != config.class_names.len()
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

pub fn save_predictions(
    network: &mut Network,
    x: &ArrayD<f32>,
    targets: &Array2<f32>,
    path: &std::path::Path,
    class_names: &[String],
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
                class_names[actual],
                class_names[predicted],
                row[predicted]
            ));
        }
    }
    write_artifact(path, csv.as_bytes())?;
    Ok(correct as f32 / sample_count as f32)
}