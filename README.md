# static-site-search-eval

`sss-eval` chunks a static site's markdown, embeds the chunks with static embedding
models (model2vec/potion), and evaluates retrieval quality. Because the model is a
lookup table rather than a neural network, it fits in a few megabytes and can run
directly in a browser, making it a viable option for client-side semantic search on
a static site.

Full usage docs land in Task 19. For now, this is a package scaffold.
