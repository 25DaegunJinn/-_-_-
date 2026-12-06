use axum::{
    routing::get,
    Router,
    response::Html,
    http::StatusCode,
};
use tower_http::services::ServeDir;
async fn hello_rust() -> Result<Html<String>, (StatusCode, String)> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("index.html");
    let html = tokio::fs::read_to_string(&path).await.map_err(|error| {
        let message = format!("Unable to read {}: {error}", path.display());
        eprintln!("{message}");
        (StatusCode::INTERNAL_SERVER_ERROR, message)
    })?;
    Ok(Html(html))
}


#[tokio::main]
async fn main() {  
    let app = Router::new().route("/", get(hello_rust))
        .nest_service("/css", ServeDir::new("css"));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:8000").await.unwrap();
    axum::serve(listener, app).await.unwrap();
}