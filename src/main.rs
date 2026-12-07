use axum::{
    routing::get,
    routing::post,
    Router,
    response::Html,
    response::IntoResponse,
    Json,
    extract::Json as ExtractJson,
};
use axum::extract::{State, Multipart};
use ndarray::Array4;
use image::imageops::FilterType;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::Mutex;
use serde::{Deserialize, Serialize};
use tower_http::services::ServeDir;

use crate::cnn::model::{Config, Network, OptimizerKind};
use crate::cnn::checkpoint::load_weights;

mod cnn;

#[derive(serde::Deserialize)]
pub struct ModelConfig {
    pub height: usize,
    pub width: usize,
    pub class_names: Vec<String>,
}

#[derive(Clone)]
struct AppState {
    network: Arc<Mutex<Network>>,
    height: usize,
    width: usize,
    class_names: Arc<Vec<String>>,
}

#[derive(Deserialize)]
struct InputData {
    text: String,
}

#[derive(Serialize)]
struct OutputData {
    converted_text: String,
}

fn load_config() -> Result<ModelConfig, Box<dyn std::error::Error>> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("config.json");

    let contents = fs::read_to_string(path)?;
    let config: ModelConfig = serde_json::from_str(&contents)?;

    if config.height == 0 || config.width == 0 || config.class_names.is_empty() {
        return Err("잘못된 모델 설정입니다.".into());
    }

    Ok(config)
}

async fn default_page() -> impl IntoResponse {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("index.html");

    let html = tokio::fs::read_to_string(&path)
        .await
        .expect("Unable to read file.");

    Html(html)
}

#[derive(Serialize)]
struct PredictionResponse {
    class_name: String,
    confidence: f32,
    probabilities: Vec<ClassProbability>,
}

#[derive(Serialize)]
struct ClassProbability {
    class_name: String,
    probability: f32,
}

async fn classify_handler(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<PredictionResponse>, (axum::http::StatusCode, String)> {

    // 1. 이미지 파일 받기
    let mut image_bytes = None;

    while let Some(field) = multipart.next_field().await
        .map_err(|e| (axum::http::StatusCode::BAD_REQUEST, e.to_string()))?
    {
        if field.name() == Some("image") {
            image_bytes = Some(
                field.bytes().await
                    .map_err(|e| (axum::http::StatusCode::BAD_REQUEST, e.to_string()))?
            );
            break;
        }
    }

    let bytes = image_bytes.ok_or((
        axum::http::StatusCode::BAD_REQUEST,
        "이미지 파일이 없습니다.".to_string(),
    ))?;

    // 2. 이미지 디코딩 및 크기 조정
    let img = image::load_from_memory(&bytes)
        .map_err(|e| (axum::http::StatusCode::BAD_REQUEST, e.to_string()))?;

    let img = img.resize_exact(
        state.width as u32,
        state.height as u32,
        FilterType::Triangle,
    ).to_rgb8();

    // 3. ndarray로 변환
    let mut input = Array4::<f32>::zeros((
        1,
        3,
        state.height,
        state.width,
    ));

    for y in 0..state.height {
        for x in 0..state.width {
            let pixel = img.get_pixel(x as u32, y as u32);

            for c in 0..3 {
                input[[0, c, y, x]] =
                    pixel[c] as f32 / 255.0 - 0.5;
            }
        }
    }

    // 4. CNN 예측
    let mut network = state.network.lock().await;
    let predictions = network.predict(input.into_dyn());

    let row = predictions.row(0);

    let (class_index, &confidence) = row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();

    let probabilities = row.iter()
        .enumerate()
        .map(|(i, &probability)| ClassProbability {
            class_name: state.class_names[i].clone(),
            probability,
        })
        .collect();

    Ok(Json(PredictionResponse {
        class_name: state.class_names[class_index].clone(),
        confidence,
        probabilities,
    }))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model_config = load_config()?;

    let mut config = Config::default();
    config.optimizer = OptimizerKind::Adam;
    config.lr = 0.001;
    config.lr_schedule = crate::cnn::model::LrSchedule::Cosine;
    config.lambda1 = 0.0;
    config.lambda2 = 0.0;
    config.drop_ratio = 0.5;

    let mut network = Network::new(config);

    network.set_cnn(model_config.height, model_config.width);

    let weights_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("artifacts")
        .join("model_weights.bin");

    load_weights(&mut network, &weights_path, &model_config)?;

    println!("Trained model loaded successfully.");

    let state = AppState {
        network: Arc::new(Mutex::new(network)),
        height: model_config.height,
        width: model_config.width,
        class_names: Arc::new(model_config.class_names),
    };
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    let app = Router::new()
        .route("/", get(default_page))
        .route("/api/classify", post(classify_handler))
        .nest_service(
            "/css",
            ServeDir::new(root.join("css"))
        )
        .nest_service(
            "/js",
            ServeDir::new(root.join("js"))
        )
        .with_state(state);

    let port: u16 = std::env::var("PORT")
        .unwrap_or_else(|_| "10000".to_string())
        .parse()?;

    let listener = tokio::net::TcpListener::bind(
        ("0.0.0.0", port)
    ).await?;

    println!("Server running on port 8000");

    axum::serve(listener, app).await?;

    Ok(())
}