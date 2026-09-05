test_that(".opnca_assert_loopback_host accepts loopback and rejects everything else", {
  expect_identical(.opnca_assert_loopback_host("127.0.0.1"), "127.0.0.1")
  expect_identical(.opnca_assert_loopback_host("localhost"), "localhost")
  expect_error(.opnca_assert_loopback_host("0.0.0.0"), "only supports binding")
})

test_that(".opnca_loopback_authorities lists both loopback spellings", {
  expect_setequal(.opnca_loopback_authorities(8080), c("127.0.0.1:8080", "localhost:8080"))
})

test_that(".opnca_valid_host_header accepts only the bound loopback authority", {
  expect_true(.opnca_valid_host_header("127.0.0.1:8080", 8080))
  expect_true(.opnca_valid_host_header("localhost:8080", 8080))
  expect_false(.opnca_valid_host_header("evil.example.com", 8080))
  expect_false(.opnca_valid_host_header("127.0.0.1:9999", 8080))
  expect_false(.opnca_valid_host_header(NULL, 8080))
})
