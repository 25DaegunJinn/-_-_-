use axum::{
    routing::get,
    routing::post,
    Router,
    response::Html,
    response::IntoResponse,
    Json,
    extract::Json as ExtractJson,
};
use serde::{Deserialize, Serialize};
use tower_http::services::ServeDir;

#[derive(Deserialize)]
struct InputData {
    text: String,
}

#[derive(Serialize)]
struct OutputData {
    converted_text: String,
}

async fn default_page() -> impl IntoResponse {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("index.html");

    let html = tokio::fs::read_to_string(&path)
        .await
        .expect("Unable to read file.");

    Html(html)
}

async fn classification_handler() -> impl IntoResponse {
    let response = OutputData {
        converted_text: String::from("Hello")
    };

    Json(response)
}

#[tokio::main]
async fn main() {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));

    let app = Router::new()
        .route("/", get(default_page))
        .route("/classification", post(classification_handler))
        .nest_service(
            "/css",
            ServeDir::new(root.join("css"))
        )
        .nest_service(
            "/js",
            ServeDir::new(root.join("js"))
        );

    let listener = tokio::net::TcpListener::bind("0.0.0.0:8000")
        .await
        .unwrap();

    println!("Server running on port 8000");

    axum::serve(listener, app).await.unwrap();
}