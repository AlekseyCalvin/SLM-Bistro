"""Cross-module projects, local Recipes and strictly opt-in private backups."""
import copy,json,tempfile,time,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock,patch
from bistro_local import projects as P,paths,statefiles,course_cloud as CC

class ProjectsTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix='bistro-course-test-');self.root=Path(self.tmp.name)
        self.patches=[patch.object(paths,'SETTINGS_DIR',self.root/'settings'),patch.object(paths,'SETTINGS_FILE',self.root/'settings/settings.json'),patch.object(paths,'ROOT',self.root/'data')]
        for p in self.patches:p.start()
        P.WORKING.clear();P.CONTEXTS.clear();P.PENDING.clear();P.CHAT_GROUPS.clear();P.EXECUTION[:]=['local']
    def tearDown(self):
        for p in self.patches[::-1]:p.stop()
        P.WORKING.clear();P.CONTEXTS.clear();P.PENDING.clear();self.tmp.cleanup()
    def create(self,auto=True):return P.create('Neural garden',str(self.root/'courses'),auto)
    def add(self,c,module='bistro',action='Generate reply',kind='conversation',group=None,**state):
        e=dict(id=str(time.time_ns()),course_id=c['id'],module=module,action=action,kind=kind,state=state,time=time.time())
        if group:e['group']=group
        P.accept([e]);return e
    def api(self,pro=False,private=True,files=None):
        api=Mock();api.whoami.return_value={'name':'fixture','isPro':pro};api.repo_info.return_value=SimpleNamespace(private=private)
        api.list_repo_files.return_value=files or [];api.create_commit.return_value=SimpleNamespace(oid='test-commit');return api
    def enable(self,c,fmt='JSONL'):
        paths.save_settings(course_hub_backup=True);c['options'].update(backup=True,trace_format=fmt);P.save()
    def test_defaults_never_upload_or_create_remote_data(self):
        c=self.create();api=self.api()
        self.assertFalse(c['options']['backup']);self.assertFalse(c['options']['checkpoint_backup'])
        with self.assertRaisesRegex(ValueError,'off'):CC.backup(api=api)
        api.assert_not_called();api.whoami.assert_not_called()
    def test_one_course_groups_chat_and_keeps_training_probe_and_artifacts(self):
        c=self.create();self.add(c,group='chat1',history='first turn');self.add(c,group='chat1',history='second turn')
        self.add(c,module='atelier',kind='training',loss=.4);self.add(c,module='sae',kind='probe',feature=35)
        P.add_artifact({'path':str(self.root/'adapter'),'kind':'adapter'});P.save()
        P.WORKING.clear();reopened=P.open_course(c['id'])
        self.assertEqual(len(reopened['events']),4);self.assertEqual(len(reopened['activities']),3)
        self.assertEqual(set(reopened['modules']),{'bistro','atelier','sae'});self.assertEqual(len(reopened['artifacts']),1)
        self.assertTrue((Path(c['folder'])/'traces.jsonl').is_file())
    def test_manual_mode_does_not_save_new_activity_through_preferences(self):
        c=self.create(False);self.add(c,note='in memory only');file=Path(c['folder'])/'course.json'
        self.assertEqual(statefiles.read(file)['events'],[]);self.assertTrue(c['dirty'])
        P.configure(True,False,False,15,'JSONL','',False,'','auto',False,False)
        self.assertEqual(statefiles.read(file)['events'],[])
        P.save();self.assertEqual(len(statefiles.read(file)['events']),1)
    def test_native_runtime_restart_retains_unsaved_course_and_chat_group(self):
        c=self.create(False);context=P.context_info(session='native-window')
        self.add(c,note='unsaved analysis',group=context['conversation_group'])
        before=P.native_snapshot();file=Path(c['folder'])/'course.json'
        self.assertEqual(statefiles.read(file)['events'],[])
        P.WORKING.clear();P.CHAT_GROUPS.clear()
        P.native_restore(before)
        self.assertEqual(P.get()['events'][0]['state']['note'],'unsaved analysis')
        self.assertEqual(P.context_info(session='native-window')['conversation_group'],context['conversation_group'])
        self.assertEqual(statefiles.read(file)['events'],[])
        P.save();self.assertEqual(statefiles.read(file)['events'][0]['state']['note'],'unsaved analysis')
    def test_native_restore_rejects_a_different_registered_folder(self):
        c=self.create(False);self.add(c,note='unsaved')
        snapshot=P.native_snapshot();snapshot['working'][c['id']]['folder']=str(self.root/'other')
        P.WORKING.clear();P.native_restore(snapshot)
        self.assertEqual(P.get()['events'],[])
    def test_pausing_stops_capture_and_worker_only_emits_events(self):
        c=self.create();P.set_context('test',{'id':c['id'],'recording':False})
        with patch.object(P,'_session',return_value='test'):P.capture('nla','Read activations',{'output':'x'})
        self.assertEqual(c['events'],[])
        P.set_context('test',{'id':c['id'],'recording':True})
        with patch.dict('os.environ',{'BISTRO_UI_BACKEND':'1'}),patch.object(P,'_session',return_value='test'):
            P.capture('nla','Read activations',{'output':'x'})
        self.assertEqual(c['events'],[]);P.accept(P.drain('test'));self.assertEqual(c['events'][0]['module'],'nla')
    def test_host_conversation_identity_survives_fresh_execution_contexts(self):
        c=self.create();context=P.context_info(session='window1')
        for _ in range(2):
            P.set_context('window1',context)
            with patch.dict('os.environ',{'BISTRO_UI_BACKEND':'1'}),patch.object(P,'_session',return_value='window1'):
                P.capture('bistro','on_chat_generate',{'reply':'hello'})
            P.accept(P.drain('window1'));P.CONTEXTS.clear()
        self.assertEqual(len(c['events']),2);self.assertEqual(len(c['activities']),1)
    def test_secrets_are_not_retained(self):
        val=P.clean({'hf_token':'credential','nested':{'api-key':'secret'},'note':'hf_abcdefghijkLMNOP1234567890 http://test?token=secret'})
        self.assertNotIn('credential',json.dumps(val));self.assertNotIn('secret',json.dumps(val));self.assertNotIn('hf_abcdefgh',json.dumps(val))
    def test_legacy_import_keeps_source_and_converts_to_project(self):
        file=self.root/'old.json';raw={'tab':'sae','title':'Old analysis','state':{'probe':'a result'},'log':[]};statefiles.write(file,raw)
        c=P.import_legacy(file,self.root/'new');self.assertEqual(c['modules']['sae']['probe'],'a result');self.assertEqual(statefiles.read(file),raw)
    def test_actual_numeric_vectors_are_searchable_and_pinned_for_chat(self):
        c=self.create();self.add(c,module='sae',note='red pigment');self.add(c,module='nla',note='blue ceramic')
        P.build_vectors(lambda texts:[[1.,0.],[0.,1.]],'fixture-embedding',{'backend':'cpu'})
        hits=P.search('ceramic',query_vector=[0.,1.]);self.assertEqual(hits[0]['module'],'nla')
        P.pin_context(hits[:1]);self.assertIn('blue ceramic',P.context_info()['context_text'])
        self.assertEqual(c['embeddings']['dimensions'],2);self.assertEqual(c['embeddings']['content_hash'],P.activity_hash(c))
    def test_backup_public_target_is_rejected_before_commit(self):
        c=self.create();self.enable(c)
        api=self.api(private=False)
        with self.assertRaisesRegex(ValueError,'private'):CC.backup(api=api)
        api.create_commit.assert_not_called()
    def test_scheduled_backup_requires_both_opt_ins_saved_changes_and_due_time(self):
        c=self.create(False);self.add(c,note='held in memory');attempted={};now=time.time()+4000
        with patch.object(CC,'backup') as backup:
            CC.run_due(attempted,now);backup.assert_not_called()
            paths.save_settings(course_hub_backup=True);c['options']['backup']=True
            CC.run_due(attempted,now);backup.assert_not_called()
            P.save();CC.run_due(attempted,now);backup.assert_called_once_with(c['id'])
            CC.run_due(attempted,now+1);backup.assert_called_once()
            CC.run_due(attempted,now+901);self.assertEqual(backup.call_count,2)
    def test_backup_lock_prevents_overlapping_process_commits(self):
        import fcntl
        c=self.create();self.enable(c);api=self.api()
        lock=paths.SETTINGS_DIR/'course-backup.lock'
        with lock.open('a') as held:
            fcntl.flock(held.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.assertEqual(CC.backup(api=api),'A Course backup is already running')
        api.whoami.assert_not_called()
    def test_backup_foreign_course_marker_is_rejected_before_commit(self):
        c=self.create();self.enable(c);api=self.api(files=['.bistro-course.json'])
        marker=self.root/'marker.json';marker.write_text('{"course_id":"another-course"}')
        with patch('huggingface_hub.hf_hub_download',return_value=str(marker)):
            with self.assertRaisesRegex(ValueError,'different Course'):CC.backup(api=api)
        api.create_commit.assert_not_called()
    def test_new_backup_dataset_is_created_private_and_rechecked(self):
        from huggingface_hub.errors import RepositoryNotFoundError
        import httpx
        c=self.create();self.enable(c);api=self.api()
        response=httpx.Response(404,request=httpx.Request('GET','https://huggingface.co/api/datasets/fixture/course'))
        api.repo_info.side_effect=[RepositoryNotFoundError('not found',response=response),SimpleNamespace(private=True)]
        CC.backup(api=api)
        self.assertTrue(api.create_repo.call_args.kwargs['private']);self.assertEqual(api.repo_info.call_count,2)
        api.create_commit.assert_called_once()
    def test_backup_is_one_private_dataset_with_real_vectors_and_no_weights_by_default(self):
        c=self.create();self.add(c,note='experiment');c['options']['embedding_model']='fixture-embedding'
        P.build_vectors(lambda texts:[[.6,.8]],'fixture-embedding');self.enable(c,'Both');api=self.api()
        result=CC.backup(api=api);self.assertIn('Private backup saved',result)
        kw=api.create_commit.call_args.kwargs;names={op.path_in_repo for op in kw['operations']}
        self.assertTrue({'course.json','traces.jsonl','embeddings.jsonl','embedding-provenance.json','.bistro-course.json'}<=names)
        self.assertFalse(any(n.startswith('checkpoints/') for n in names));self.assertEqual(api.create_commit.call_args.args[0],'fixture/bistro-course-'+c['id'])
    def test_checkpoint_backup_requires_pro_and_uses_whitelist(self):
        c=self.create();root=self.root/'adapter';root.mkdir();(root/'adapter_model.safetensors').write_bytes(b'fixture')
        (root/'adapter_config.json').write_text('{"base_model_name_or_path":"fixture"}');(root/'hf2.txt').write_text('no upload')
        (root/'private.txt').write_text('no upload');P.add_artifact({'path':str(root),'kind':'adapter'});self.enable(c);c['options']['checkpoint_backup']=True;P.save()
        api=self.api()
        with self.assertRaisesRegex(ValueError,'Pro'):CC.backup(api=api)
        api.create_commit.assert_not_called();api=self.api(pro=True);CC.backup(api=api)
        names={op.path_in_repo for op in api.create_commit.call_args.kwargs['operations']}
        self.assertTrue(any(n.endswith('adapter_model.safetensors') for n in names));self.assertFalse(any(n.endswith('private.txt') or n.endswith('hf2.txt') for n in names))
    def test_embedded_backup_refreshes_stale_index_before_remote_mutation(self):
        c=self.create();self.add(c,note='updated');c['options']['embedding_model']='fixture-embedding';self.enable(c,'Embeddings');api=self.api()
        def index(course):P.build_vectors(lambda texts:[[1.,0.]],'fixture-embedding');P.save()
        with patch('bistro_local.course_vectors.refresh_for_backup',side_effect=index) as refresh:CC.backup(api=api)
        refresh.assert_called_once();self.assertEqual(c['embeddings']['content_hash'],P.activity_hash(c))
    def test_recipe_applies_values_without_model_worker(self):
        from bistro_local.ui.course_ui import dispatch
        fields=[dict(module='bistro',id=1,key='Temperature',kind='dial',type='Slider',choices=None,default=.4),dict(module='bistro',id=2,key='Max New Tokens',kind='dial',type='Slider',choices=None,default=512)]
        from bistro_local.ui_host import CLIENT
        before=CLIENT.process
        out=dispatch({'op':'recipe','fields':fields,'module':'bistro'},'Creative writing')
        self.assertEqual(out[1]['value'],1.);self.assertEqual(out[2]['value'],2048);self.assertIs(CLIENT.process,before)
    def test_course_context_reaches_shared_inference_wrapper_without_replacing_question(self):
        from bistro_local import tools,skills
        c=self.create();self.add(c,module='nla',action='Read activation',note='blue ceramic experiment')
        P.pin_context(P.search('ceramic'));seen={}
        def inference(user_message,raw_history,system_prompt):
            seen.update(user_message=user_message,system_prompt=system_prompt);yield 'captured'
        with patch.object(tools.CHAT,'tools',return_value=[]),patch.object(skills,'instructions',return_value=''):
            self.assertEqual(list(tools.with_tools(inference,lambda x:None)('what happened?',[],'Be precise')),['captured'])
        self.assertEqual(seen['user_message'],'what happened?');self.assertIn('blue ceramic experiment',seen['system_prompt']);self.assertTrue(seen['system_prompt'].startswith('Be precise'))
    def test_rendered_progress_has_context_and_actual_percentage(self):
        from bistro_local import progress
        v=dict(id='fixture',status='running',label='Load model',model='lab/model',source='Hugging Face',runtime='MLX',destination='/test/models',completed=25e6,total=100e6,unit='bytes',phase='Downloading')
        rendered=progress.render(v)
        for x in ('25.0%','25.0 / 100.0 MB','lab/model','/test/models','role="progressbar"','aria-valuenow="25.0"'):self.assertIn(x,rendered)
    def test_menu_poll_keeps_its_output_shape_and_skips_unchanged_controls(self):
        from bistro_local.ui.workspace_ui import poll_values
        from bistro_local import workspace as W
        W.select('fixture/model')
        roles=['inference_repo','training_repo','subject']
        with patch('bistro_local.ui.workspace_ui.choices',return_value=[('Fixture','fixture/model')]):
            first=poll_values('',roles);W.set_runtime('float32','none','torch · CPU','auto','none',1)
            second=poll_values(first[-1],roles)
        self.assertEqual(len(first),6);self.assertEqual(len(second),len(first));self.assertTrue(all(x=={'__type__':'update'} for x in second))
    def test_runtime_label_uses_live_torch_device_without_facade_metadata(self):
        from bistro_local.workspace import runtime_label
        for device in ('cpu','mps','cuda'):
            model=SimpleNamespace(parameters=lambda:iter([SimpleNamespace(device=SimpleNamespace(type=device))]))
            self.assertEqual(runtime_label(SimpleNamespace(model=model)),'torch · '+device.upper())
            self.assertEqual(runtime_label(SimpleNamespace(model=model,runtime='torch · '+device)),'torch · '+device.upper())
        self.assertEqual(runtime_label(SimpleNamespace(runtime='mlx')),'mlx')
    def test_clearing_an_idle_conversation_does_not_start_execution(self):
        from bistro_local.ui_host import CLIENT,lightweight_direct
        with patch.object(CLIENT,'process',None),patch.object(CLIENT,'start') as start:
            clear=lightweight_direct({'local':None,'name':'on_clear','outputs':[1,2]})
            self.assertEqual(clear(),([],[]));start.assert_not_called()
    def test_new_window_resumes_current_course_instead_of_cached_layout_selection(self):
        from bistro_local.ui.course_ui import dispatch
        first=self.create();second=P.create('Another Course',self.root/'courses')
        value=dispatch({'op':'resume','fields':[]})
        self.assertEqual(value[0]['value'],second['id']);self.assertNotEqual(P.current_id(),first['id'])
        P.open_course('');self.assertEqual(dispatch({'op':'resume','fields':[]})[0]['value'],'')

if __name__=='__main__':unittest.main()
