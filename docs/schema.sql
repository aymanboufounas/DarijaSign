CREATE TABLE datasets (
	id SERIAL NOT NULL, 
	name TEXT NOT NULL, 
	source TEXT NOT NULL, 
	license TEXT NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	UNIQUE (name)
);

CREATE TABLE models (
	id SERIAL NOT NULL, 
	run TEXT NOT NULL, 
	spec JSON NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	UNIQUE (run)
);

CREATE TABLE sign_labels (
	id SERIAL NOT NULL, 
	code TEXT NOT NULL, 
	gloss TEXT NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	UNIQUE (code)
);

CREATE TABLE signers (
	id SERIAL NOT NULL, 
	alias TEXT NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	UNIQUE (alias)
);

CREATE TABLE training_jobs (
	id SERIAL NOT NULL, 
	run TEXT NOT NULL, 
	config JSON NOT NULL, 
	status TEXT NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	UNIQUE (run)
);

CREATE TABLE translation_history (
	id SERIAL NOT NULL, 
	language TEXT NOT NULL, 
	content TEXT NOT NULL, 
	voice TEXT NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id)
);

CREATE TABLE users (
	id SERIAL NOT NULL, 
	alias TEXT NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	UNIQUE (alias)
);

CREATE TABLE application_settings (
	id SERIAL NOT NULL, 
	user_id INTEGER NOT NULL, 
	preferences JSON NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	FOREIGN KEY(user_id) REFERENCES users (id)
);

CREATE TABLE audio_files (
	id SERIAL NOT NULL, 
	history_id INTEGER NOT NULL, 
	path TEXT NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	FOREIGN KEY(history_id) REFERENCES translation_history (id)
);

CREATE TABLE model_metrics (
	id SERIAL NOT NULL, 
	model_id INTEGER NOT NULL, 
	results JSON NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	FOREIGN KEY(model_id) REFERENCES models (id)
);

CREATE TABLE video_samples (
	id SERIAL NOT NULL, 
	dataset_id INTEGER NOT NULL, 
	signer_id INTEGER NOT NULL, 
	path TEXT NOT NULL, 
	sha256 TEXT NOT NULL, 
	consent BOOLEAN NOT NULL, 
	conditions JSON NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	FOREIGN KEY(dataset_id) REFERENCES datasets (id), 
	FOREIGN KEY(signer_id) REFERENCES signers (id), 
	UNIQUE (path), 
	UNIQUE (sha256)
);

CREATE TABLE annotations (
	id SERIAL NOT NULL, 
	sample_id INTEGER NOT NULL, 
	label_id INTEGER NOT NULL, 
	kind TEXT NOT NULL, 
	translations JSON NOT NULL, 
	reviewed BOOLEAN NOT NULL, 
	created TIMESTAMP WITH TIME ZONE DEFAULT now(), 
	PRIMARY KEY (id), 
	FOREIGN KEY(sample_id) REFERENCES video_samples (id), 
	FOREIGN KEY(label_id) REFERENCES sign_labels (id)
);
