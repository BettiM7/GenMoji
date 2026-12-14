# latexmk -pdf main.tex  ->  build/main.pdf
$pdf_mode = 1;
$out_dir = 'build';
ensure_path('BIBINPUTS', '.');
