//! Exercise session-only model selection through picker key events.

use super::*;

#[tokio::test]
async fn existing_thread_picker_saves_only_a_model_switch() {
    let (mut chat, mut rx, _) = make_chatwidget_manual(Some("gpt-5.5")).await;
    handle_turn_started(&mut chat, "turn-1");
    chat.open_reasoning_popup(get_available_model(&chat, "gpt-5.5"));
    let popup = render_bottom_popup(&chat, /*width*/ 80);
    insta::assert_snapshot!(popup.trim_end().lines().last().unwrap().trim(), @"enter session · esc back");
    while rx.try_recv().is_ok() {}
    chat.handle_key_event(KeyCode::Down.into());
    chat.handle_key_event(KeyCode::Enter.into());
    assert_matches!(rx.try_recv().unwrap(), AppEvent::SelectSessionModel { .. });

    chat.open_reasoning_popup(get_available_model(&chat, "gpt-5.6-terra"));
    while rx.try_recv().is_ok() {}
    chat.handle_key_event(KeyCode::Enter.into());
    assert_matches!(rx.try_recv().unwrap(), AppEvent::ApplyModelSelection { .. });
}

#[tokio::test]
async fn session_model_selection_accepts_final_choices_without_saving() {
    check_session_selection(/*alternate_provider*/ false).await;
}

#[tokio::test]
async fn enter_on_an_alternate_provider_only_changes_the_session() {
    check_session_selection(/*alternate_provider*/ true).await;
}

async fn check_session_selection(alternate_provider: bool) {
    for picker in [
        "auto",
        "single",
        "default_only",
        "reasoning",
        "max",
        "ultra",
    ] {
        let (mut chat, mut rx, _op_rx) = make_chatwidget_manual(Some("gpt-5.5")).await;
        let effort = match picker {
            "max" => ReasoningEffortConfig::Max,
            "ultra" => ReasoningEffortConfig::Ultra,
            _ => ReasoningEffortConfig::High,
        };
        let mut preset = get_available_model(&chat, "gpt-5.5");
        preset.default_reasoning_effort = effort.clone();
        preset.supported_reasoning_efforts = vec![ReasoningEffortPreset {
            effort: effort.clone(),
            description: "Selected effort".into(),
        }];
        if picker == "auto" {
            preset.model = "codex-auto-test".into();
        }
        let expected_model = preset.model.clone();
        if picker == "default_only" {
            preset.supported_reasoning_efforts.clear();
        }
        if alternate_provider {
            chat.set_model_provider("alternate");
            Arc::make_mut(&mut chat.model_catalog).set_models(vec![preset.clone()]);
            if picker == "default_only" {
                let plan = collaboration_modes::plan_mask(&chat.model_catalog).expect("Plan mode");
                chat.set_collaboration_mask(plan);
            }
        }
        match picker {
            "auto" | "single" | "default_only" => chat.open_model_popup_with_presets(vec![preset]),
            "max" | "ultra" => chat.open_advanced_reasoning_popup(preset),
            "reasoning" => {
                chat.set_reasoning_effort(Some(effort.clone()));
                preset
                    .supported_reasoning_efforts
                    .push(ReasoningEffortPreset {
                        effort: ReasoningEffortConfig::Low,
                        description: "Low effort".into(),
                    });
                chat.open_reasoning_popup(preset);
            }
            _ => unreachable!(),
        }
        while rx.try_recv().is_ok() {}
        if alternate_provider {
            let popup = render_bottom_popup(&chat, /*width*/ 80);
            assert!(
                popup.contains("Changes apply only to this session."),
                "{popup}"
            );
            assert!(popup.contains("enter session"), "{popup}");
            if picker == "single" {
                assert_chatwidget_snapshot!("alternate_provider_model_picker", popup);
            }
            chat.handle_key_event(KeyEvent::from(KeyCode::Enter));
        } else {
            chat.handle_key_event(KeyEvent::from(KeyCode::Char('s')));
        }
        let mut selected = rx.try_recv().expect("session-only selection");
        if let AppEvent::OpenReasoningPopup { model } = selected {
            chat.open_reasoning_popup(model);
            selected = std::iter::from_fn(|| rx.try_recv().ok())
                .find(|event| !matches!(event, AppEvent::SettingsSelectionClosed))
                .expect("single-effort selection");
        }
        assert_matches!(selected, AppEvent::SelectSessionModel { model, effort: selected_effort, service_tier: None }
            if model == expected_model && selected_effort.as_ref() == Some(&effort));
        assert!(chat.bottom_pane.no_modal_or_popup_active(), "{picker}");
        assert!(
            std::iter::from_fn(|| rx.try_recv().ok()).all(|event| matches!(
                event,
                AppEvent::InsertHistoryCell(_) | AppEvent::SettingsSelectionClosed
            )),
            "{picker}"
        );
    }
}

#[tokio::test]
async fn session_model_selection_notifies_the_original_task_after_each_final_astra_choice() {
    for picker in ["model", "reasoning", "advanced"] {
        let (mut chat, mut events, _ops) = make_chatwidget_manual(Some("gpt-5.5")).await;
        let thread_id = ThreadId::new();
        chat.thread_id = Some(thread_id);
        let mut preset = get_available_model(&chat, "gpt-5.5");
        preset.model = "gpt-6-astra".into();
        let effort = if picker == "advanced" {
            ReasoningEffortConfig::Max
        } else {
            ReasoningEffortConfig::High
        };
        preset.default_reasoning_effort = effort.clone();
        preset.supported_reasoning_efforts = vec![ReasoningEffortPreset {
            effort: effort.clone(),
            description: "Selected effort".into(),
        }];
        match picker {
            "model" => chat.open_model_popup_with_presets(vec![preset]),
            "reasoning" => {
                preset
                    .supported_reasoning_efforts
                    .push(ReasoningEffortPreset {
                        effort: ReasoningEffortConfig::Low,
                        description: "Low effort".into(),
                    });
                chat.open_reasoning_popup(preset);
            }
            "advanced" => chat.open_advanced_reasoning_popup(preset),
            _ => unreachable!(),
        }
        while events.try_recv().is_ok() {}
        chat.handle_key_event(KeyCode::Char('s').into());

        assert_matches!(events.try_recv(), Ok(AppEvent::AstraSelectedFromModelPicker {
            thread_id: selected_thread,
            model,
            action: AstraModelPickerAction::SelectSessionModel { effort: selected_effort, service_tier: None },
        }) if selected_thread == thread_id && model == "gpt-6-astra" && selected_effort == Some(effort));
        assert!(
            std::iter::from_fn(|| events.try_recv().ok()).all(|event| matches!(
                event,
                AppEvent::InsertHistoryCell(_) | AppEvent::SettingsSelectionClosed
            ))
        );
        assert!(chat.bottom_pane.no_modal_or_popup_active(), "{picker}");
    }
}

#[tokio::test]
async fn model_settings_only_command_accepts_the_current_hidden_model() {
    let (mut chat, mut events, _ops) =
        make_chatwidget_manual(/*model_override*/ Some("gpt-5.5")).await;
    chat.thread_id = Some(ThreadId::new());
    let mut preset = get_available_model(&chat, "gpt-5.5");
    preset.show_in_picker = false;
    set_test_model_catalog(&mut chat, vec![preset]);

    chat.handle_model_command_args("--reasoning high --speed standard");

    assert_matches!(events.try_recv(), Ok(AppEvent::SelectSessionModel {
        model,
        effort: Some(ReasoningEffortConfig::High),
        service_tier: Some(service_tier),
    }) if model == "gpt-5.5" && service_tier == SERVICE_TIER_DEFAULT_REQUEST_VALUE);

    while events.try_recv().is_ok() {}
    chat.handle_model_command_args("gpt-5.5 --reasoning=high");
    assert!(
        std::iter::from_fn(|| events.try_recv().ok()).all(|event| !matches!(
            event,
            AppEvent::SelectSessionModel { .. } | AppEvent::AstraSelectedFromModelPicker { .. }
        ))
    );
}

#[tokio::test]
async fn model_speed_completion_and_submission_follow_the_target_model() {
    let (mut chat, mut events, _ops) = make_chatwidget_manual(Some("gpt-5.4")).await;
    chat.thread_id = Some(ThreadId::new());
    set_fast_mode_test_catalog(&mut chat);
    Arc::make_mut(&mut chat.model_catalog).models_mut()[1]
        .service_tiers
        .push(codex_protocol::openai_models::ModelServiceTier {
            id: "flex".into(),
            name: "Flex".into(),
            description: String::new(),
        });
    chat.set_feature_enabled(Feature::FastMode, /*enabled*/ true);

    chat.bottom_pane
        .set_composer_text("/model --speed=".into(), vec![], vec![]);
    let popup = normalize_snapshot_paths(render_bottom_popup(&chat, /*width*/ 60));
    chat.handle_model_command_args("--speed=flex");
    let errors = drain_insert_history(&mut events);
    let error = lines_to_single_string(&errors[0]);
    insta::assert_snapshot!("model_speed_choices", format!("{popup}\n{error}"));

    chat.bottom_pane
        .set_composer_text("/model gpt-5.2 --speed=f".into(), vec![], vec![]);
    chat.handle_key_event(KeyCode::Tab.into());
    assert_eq!(
        chat.bottom_pane.composer_text(),
        "/model gpt-5.2 --speed=flex"
    );
    chat.handle_model_command_args("gpt-5.2 --speed=flex");
    assert_matches!(events.try_recv(), Ok(AppEvent::SelectSessionModel {
        model, service_tier: Some(tier), ..
    }) if model == "gpt-5.2" && tier == "flex");

    chat.bottom_pane
        .set_composer_text("/model gpt-5.2 --speed=f".into(), vec![], vec![]);
    chat.clear_account_models(/*except_provider*/ None);
    assert!(chat.bottom_pane.no_modal_or_popup_active());
}

#[tokio::test]
async fn session_model_selection_hides_conflicting_shortcut() {
    let (mut chat, mut rx, _op_rx) = make_chatwidget_manual(Some("gpt-5.5")).await;
    let mut config = codex_config::types::TuiKeymap::default();
    config.list.accept = Some(codex_config::types::KeybindingsSpec::One(
        codex_config::types::KeybindingSpec("s".into()),
    ));
    let keymap = RuntimeKeymap::from_config(&config).expect("valid list keymap");
    chat.bottom_pane.set_keymap_bindings(&keymap);
    let preset = get_available_model(&chat, "gpt-5.5");
    chat.open_reasoning_popup(preset);
    let popup = render_bottom_popup(&chat, /*width*/ 100);
    assert!(!popup.contains("s session"), "{popup}");
    while rx.try_recv().is_ok() {}
    chat.handle_key_event(KeyEvent::from(KeyCode::Char('s')));
    assert!(
        std::iter::from_fn(|| rx.try_recv().ok())
            .any(|event| matches!(event, AppEvent::ApplyModelSelection { .. }))
    );
}

#[tokio::test]
async fn parent_owned_subagent_focus_accepts_session_only_model_settings() {
    let (mut chat, mut events, _ops) =
        make_chatwidget_manual(/*model_override*/ Some("gpt-5.5")).await;
    chat.thread_id = Some(ThreadId::new());
    let mut preset = get_available_model(&chat, "gpt-5.5");
    preset.default_reasoning_effort = ReasoningEffortConfig::Medium;
    preset.supported_reasoning_efforts = vec![
        ReasoningEffortPreset {
            effort: ReasoningEffortConfig::Low,
            description: "Low".into(),
        },
        ReasoningEffortPreset {
            effort: ReasoningEffortConfig::Medium,
            description: "Medium".into(),
        },
        ReasoningEffortPreset {
            effort: ReasoningEffortConfig::High,
            description: "High".into(),
        },
    ];
    set_test_model_catalog(&mut chat, vec![preset.clone()]);
    chat.set_reasoning_effort(Some(ReasoningEffortConfig::Medium));
    chat.set_parent_owned_thread();
    while events.try_recv().is_ok() {}

    // Bare /model passes the parent-owned guard and opens the picker.
    chat.bottom_pane
        .set_composer_text("/model".to_string(), Vec::new(), Vec::new());
    chat.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(
        !chat.bottom_pane.no_modal_or_popup_active(),
        "focused sub-agent should open the model picker"
    );
    assert!(chat.model_popup_request_id.is_some());
    chat.handle_key_event(KeyEvent::from(KeyCode::Esc));
    while events.try_recv().is_ok() {}

    // The inline-arg form dispatches and stays session-only.
    chat.bottom_pane.set_composer_text(
        "/model gpt-5.5 --reasoning=high".to_string(),
        Vec::new(),
        Vec::new(),
    );
    chat.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    let dispatched = std::iter::from_fn(|| events.try_recv().ok()).collect::<Vec<_>>();
    assert!(
        dispatched.iter().any(|event| matches!(
            event,
            AppEvent::SelectSessionModel { model, effort: Some(ReasoningEffortConfig::High), .. }
                if model == "gpt-5.5"
        )),
        "{dispatched:?}"
    );
    assert!(
        !dispatched.iter().any(|event| matches!(
            event,
            AppEvent::ApplyModelSelection { .. } | AppEvent::UpdateModel(_)
        )),
        "{dispatched:?}"
    );

    // Accepting a picker choice on a focused sub-agent never persists global defaults.
    chat.open_model_popup_with_presets(vec![preset.clone()]);
    let popup = render_bottom_popup(&chat, /*width*/ 80);
    assert!(
        popup.contains("Changes apply only to this session."),
        "{popup}"
    );
    chat.handle_key_event(KeyEvent::from(KeyCode::Enter));
    // The model picker steps through effort selection before committing the choice.
    let routed = std::iter::from_fn(|| events.try_recv().ok()).collect::<Vec<_>>();
    let effort_model = routed.iter().find_map(|event| match event {
        AppEvent::OpenReasoningPopup { model } => Some(model.clone()),
        _ => None,
    });
    let Some(effort_model) = effort_model else {
        panic!("model picker should route through effort selection, {routed:?}");
    };
    chat.open_reasoning_popup(effort_model);
    chat.handle_key_event(KeyEvent::from(KeyCode::Enter));
    let picked = std::iter::from_fn(|| events.try_recv().ok()).collect::<Vec<_>>();
    assert!(
        picked.iter().any(
            |event| matches!(event, AppEvent::SelectSessionModel { model, .. }
                if model == "gpt-5.5")
        ),
        "{picked:?}"
    );
    assert!(
        !picked.iter().any(|event| matches!(
            event,
            AppEvent::ApplyModelSelection { .. } | AppEvent::UpdateModel(_)
        )),
        "{picked:?}"
    );

    // Alt+. steps reasoning effort for the live turn while focused.
    chat.handle_key_event(KeyEvent::new(KeyCode::Char('.'), KeyModifiers::ALT));
    assert!(
        std::iter::from_fn(|| events.try_recv().ok())
            .any(|event| matches!(event, AppEvent::UpdateReasoningEffort(_))),
        "effort shortcut should work on a focused sub-agent"
    );

    // /presets opens the preset menu while focused.
    chat.bottom_pane
        .set_composer_text("/presets".to_string(), Vec::new(), Vec::new());
    chat.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(
        chat.quick_dial_menu,
        "focused sub-agent should open the preset menu"
    );
    chat.cancel_quick_dial_menu();

    // A read-only view still blocks settings commands and effort shortcuts.
    let (mut chat, mut events, _ops) =
        make_chatwidget_manual(/*model_override*/ Some("gpt-5.5")).await;
    chat.thread_id = Some(ThreadId::new());
    set_test_model_catalog(&mut chat, vec![preset]);
    chat.show_read_only_thread(ReadOnlyThread::Archived);
    drain_insert_history(&mut events);

    chat.bottom_pane
        .set_composer_text("/model gpt-5.5".to_string(), Vec::new(), Vec::new());
    chat.handle_key_event(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE));
    assert!(chat.model_popup_request_id.is_none());

    chat.handle_key_event(KeyEvent::new(KeyCode::Char('.'), KeyModifiers::ALT));
    let read_only_events = std::iter::from_fn(|| events.try_recv().ok()).collect::<Vec<_>>();
    assert!(
        !read_only_events
            .iter()
            .any(|event| matches!(event, AppEvent::UpdateReasoningEffort(_))),
        "{read_only_events:?}"
    );
}

#[tokio::test]
async fn provider_switch_blocks_cached_choices_in_old_and_new_chats() {
    let (mut chat, mut events, _ops) = make_chatwidget_manual(Some("gpt-5.5")).await;
    let original = ThreadId::new();
    chat.thread_id = Some(original);
    let backend = crate::backend_id::BackendId::new();
    Arc::make_mut(&mut chat.model_catalog).backend = Some(backend);
    chat.handle_model_command_args("gpt-5.5");
    assert!(
        std::iter::from_fn(|| events.try_recv().ok()).any(|event| matches!(
            event, AppEvent::ScopedModelPicker { backend: origin, thread_id: Some(id), .. }
            if origin == backend && id == original
        ))
    );
    let model = get_available_model(&chat, "gpt-5.5");
    chat.open_model_popup();
    let request = chat.model_popup_request_id.expect("catalog request");
    chat.open_reasoning_popup(model.clone());
    *chat.model_catalog().provider_write.lock().await = true;
    chat.dismiss_stale_model_picker();
    insta::assert_snapshot!(chat.model_picker_unavailable().unwrap(), @"The model list may be out of date. Restart the app server and TUI to refresh /model.");
    assert!(chat.no_modal_or_popup_active());
    assert!(!chat.on_models_loaded(request, Ok(vec![model])));
    for thread in [original, ThreadId::new()] {
        chat.thread_id = Some(thread);
        if thread != original {
            chat.config.model_provider_id = "gateway".into();
        }
        while events.try_recv().is_ok() {}
        chat.open_model_popup();
        chat.handle_model_command_args("gpt-5.5");
        assert!(chat.no_modal_or_popup_active());
        assert!(
            std::iter::from_fn(|| events.try_recv().ok()).all(|event| !matches!(
                event,
                AppEvent::FetchModels { .. }
                    | AppEvent::SelectSessionModel { .. }
                    | AppEvent::ScopedModelPicker { .. }
                    | AppEvent::AstraSelectedFromModelPicker { .. }
            ))
        );
    }
}
