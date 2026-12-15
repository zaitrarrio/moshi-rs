fn main() {
    let cfg = match moshi_server::Config::from_env() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{{\"event\":\"config_error\",\"error\":{e:?}}}");
            std::process::exit(2);
        }
    };
    if let Err(e) = moshi_server::serve(cfg) {
        eprintln!("{{\"event\":\"fatal\",\"error\":{e:?}}}");
        std::process::exit(1);
    }
}
